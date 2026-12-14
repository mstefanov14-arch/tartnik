"""
ajslice.slicer.widen — features thinner than one trace are WIDENED to one trace, not dropped (v0.6).

Features that the chosen size makes thinner than one trace are widened to one trace: the internal geometry changes,
and the 3D structure if needed, but its internal pattern stays (like an infill geometry) — widened to the trace,
keeping the original shape and gaps.

What this module does (ours):

1. `apply_widen(layers, profile)` — after slicing: every contour the min-trace filter removed from a layer
   (`SliceLayer.dropped_polygons`: the isolated loops the fast engine pre-filters and the contours
   `_filter_subtrace` drops) goes BACK into the layer's polygons and is listed in `SliceLayer.widened_polygons`.
   The classifier then prints it like any thin section: a compact one as a point drop / pillar, an elongated or
   branched one as ONE trace of the line width along its medial-axis centreline (`classify.wall_centrelines`) —
   so the pattern keeps its layout: same outline, same strokes, same gaps, each stroke drawn as one trace.
   Only slicing noise (a section smaller than (droplet / 30)², as the fillet noise filter) is still dropped.
   Widened features whose printed footprints overlap (one-trace bead = the contour grown to the line width; a point
   drop = a disc of stroke / 2 + ArcR − droplet / 2) — with each other or with a printed section — would print as one blob of
   overlapping deposits: they are MERGED into that footprint (`SliceLayer.merged_polygons`), printed as one region, and
   reported (the pattern is not kept there).  Without this, a lattice far below the min trace (the Eiffel's at 750 µm:
   24,480 sub-trace contours) became 4,083 point-drop struts 10 µm apart and 712,375 CLEARANCE warnings (ours,
   2026-10-28).
2. `check_gaps(plan)` — widening a stroke from w to one line width narrows the gaps next to it.  For every
   enclosed gap of a layer with widened features, printed-over holes (narrower than the min trace) or thin sections
   with holes (< 2 droplets, one trace along the centreline): the design opening (widest inscribed circle of the gap)
   vs the printed opening (the gap minus the beads of the paths and the discs of the pillars on that layer);
   a gap whose status gets worse — closed (< the min trace: the spread fills it) or narrowed below the clearance —
   is counted, and each such layer gets a GAP WARN — except that a run of consecutive layers that close the same gaps
   (no new gap starts closing; nothing else warned of) gets one GAP WARN for the run, on its first layer, the other
   layers of the run an INFO with their own facts (`_gap_flags`); so does a run of layers that narrow the same gaps
   below the clearance (a run is of one kind).  The scale that keeps a gap open at the clearance, with
   strokes of width w on both sides at the current size s (both widened to the line width L):
       opening(s') = (gap + w) · s'/s − L ≥ clearance   →   s' ≥ s · (clearance + L) / (gap + w)
   (est.: both sides assumed widened strokes of the gap's neighbours' mean width; ours).
3. `widened_flags(layers, profile)` — one INFO flag per layer that prints widened features (the inspector's
   explanation), plus `report()` for the summary / notes.
4. v1.1 `find_thin_walls(layers, paths, columns, profile)` — after classify: THIN WALLS OF A WIDER SECTION.  A wall
   joined to a wide section (Benchy's hull side walls, ≈ 20 µm, joined to the bow and stern at 500 µm) is no
   separate contour, so the min-trace filter and step 1 never see it; the fill's outline is set half a line width
   inside the contour (v0.8 edge inset), so a branch narrower than one line erodes away and no path reaches it — the
   same for a thick wall's rings, or a medial-axis wall's pruned spurs (a strut's drop is its print: not searched).
   Each part of a printed section that no bead / drop covers (`thin_wall_pieces`: beads of the line width, drops
   stroke / 2 + ArcR − droplet / 2) and that is a thin wall — no wider than one line, wall-shaped (not a bead's rounded corner), a
   branch leaving the print (not a strip along a deposit's edge), with a centreline (the THIN_WALL_* tests) — is
   widened like the rest: ONE trace of the line width along its middle (`classify.wall_centrelines`), the paths of the section itself
   (ids N<k>_<i>_<j>, the section's own feature for CLEARANCE).  The classify rules are not changed: the existing
   paths stay as they are, and every check (CLEARANCE, SUPPORT, the gap check of step 2, …) judges the new traces.
   With widening off (`thin="drop"`) the same walls are only reported: a WARN SUBTRACE per layer, with their width.
   `thin_wall_flags` — no silent loss: a thin wall the centreline search cannot trace, and a sub-trace contour the fast
   engine could not rebuild (`unrecovered` of step 1), get a WARN SUBTRACE on their layer with area and place; a
   thin wall whose centreline search stopped with an error (the Voronoi diagram raised) gets one naming its section
   and the error, whatever its size.
5. v1.1 `thin_wall_clearance_flags(plan)` — CLEARANCE for the traces of step 4 where the existing rule cannot see
   them: that rule represents a feature with outline paths by its outlines, and a trace lies outside them (Benchy at
   500 µm: hull arms traced 13.6 µm from the cabin's walls at 300, unflagged); and a trace against the other paths of
   its own section across a design gap (a slot or hole between them, not the branch's root).  Same WARN and wording.

Distinct features that widening brings closer than the clearance are the existing CLEARANCE rule's job
(`rules.constraints.check_path_clearance`; step 5 for the thin-wall traces it cannot see); this module looks at the
gaps INSIDE a pattern (holes of the layer).
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..model import Flag, ProcessProfile, Severity, check_layer_count, deposit_mm, printed_arc_radius_mm
from ..progress import poll
from . import reuse

#: a dropped section smaller than (droplet × this)² is slicing noise, not a feature (same fraction as the fillet noise
#: filter `fillets.FILLET_MIN_WIDTH_DROPLETS`) [ASSUMED] (ours)
NOISE_SIDE_DROPLETS = 1.0 / 30.0
#: GAP flags list at most this many gaps per layer in the message (the counts are complete)
_STATUS_RANK = {"ok": 0, "narrow": 1, "closed": 2}


def _union(geoms):
    """`unary_union(geoms)`, robust to a GEOS TopologyException (1.7a: the corner link at 300-LFP /
    380 µm, a bead cover with a self-touching part: "side location conflict"): only on that exception are the parts
    put on the 0.1 µm grid uses for the same failure (`optimize.pins.SNAP_MM`), the grid itself not kept, and
    unioned again.  Where the union works nothing changes."""
    geoms = list(geoms)
    try:
        return unary_union(geoms)
    except shapely.errors.GEOSException as first:
        return _retry_on_grid(first, lambda: unary_union([_on_grid(g) for g in geoms]))


class GridRetryFailed(shapely.errors.GEOSException):
    """GEOS failed, and failed again on the grid (`_retry_on_grid`): not retried a second time."""


def _retry_on_grid(first: Exception, retry):
    """`retry()` (the grid step of `_union` / `_uncovered`); when it fails too (1.7a: its own
    `make_valid` / `union_all` / `set_precision` / difference raise), ONE GEOS error on one line naming both failures,
    raised from the second — the optimizer's design-level catch then names the design a defect with that reason (A2)."""
    try:
        return retry()
    except GridRetryFailed:
        raise
    except shapely.errors.GEOSException as second:
        a = (str(first).splitlines() or [first.__class__.__name__])[0]
        b = (str(second).splitlines() or [second.__class__.__name__])[0]
        raise GridRetryFailed(f"{a} — and again on the 0.1 µm grid after making the parts valid: {b}") from second


#: the 0.1 µm grid of `_on_grid`, mm.  The same value as `optimize.pins.SNAP_MM` (a test holds the two equal), written
#: here and not imported: a slice must not depend on the optimizer's files (the cache's slice key reads the slicer's
#: sources; importing `optimize.pins` made every slice stale on any change to the pins — test_v17_t1, found by a
#: gate run's middle tier, 2026-11-23)
GRID_MM = 1e-4


def _on_grid(g):
    """`g` made valid (GEOS's `make_valid`, its polygons only) with its coordinates on the 0.1 µm grid of
    `optimize.pins.SNAP_MM`, the grid itself not kept (as `pins.robust_sections`: a geometry carrying GEOS's precision
    grid is built differently downstream).  The grid alone is not enough on the row-D cover: it then stops on "unable to
    assign free hole to a shell"."""
    if g is None or g.is_empty:
        return g
    if not g.is_valid:
        g = shapely.make_valid(g)
        polys = [q for q in shapely.get_parts(g) if q.geom_type in ("Polygon", "MultiPolygon")]
        g = shapely.union_all(polys) if len(polys) != 1 else polys[0]
    return shapely.set_precision(shapely.set_precision(g, GRID_MM), 0.0)


def _uncovered(P, cover: list):
    """`P` less the union of `cover` (`thin_wall_pieces`); on a GEOS TopologyException in the difference both sides
    go on the grid of `_on_grid` and it is taken again (row D, as `_union`)."""
    if not cover:
        return P
    try:
        return P.difference(_union(cover))
    except GridRetryFailed:
        raise
    except shapely.errors.GEOSException as first:
        return _retry_on_grid(first, lambda: _on_grid(P).difference(unary_union([_on_grid(g) for g in cover])))


def _canonical(polys):
    from .slice import _canonical as c
    return c(polys)


def _bead(p: Polygon, profile: ProcessProfile):
    """(printed footprint, footprint width mm, design width mm) of one widened contour: a compact one (the strut rule:
    MRR aspect ≤ 2.5, Ø ≤ pillar max) is a point drop / pillar — a disc of radius stroke / 2 + ArcR − droplet / 2, ArcR = clamp(D/2,
    d/2, 1.5 d); an elongated one is one trace of the line width along its centreline ≈ the contour grown by
    (L − w) / 2, w = 2·area / perimeter (ours, [ASSUMED] footprint model)."""
    from .slice import polygon_mrr_dims
    d, lw = profile.droplet_mm, profile.line_width_mm
    short, long_ = polygon_mrr_dims(p)
    r_eq = math.sqrt(max(p.area, 0.0) / math.pi)
    if short > 0 and long_ / short <= 2.5 and 2.0 * r_eq <= profile.pillar_max_diam_mm:
        r = min(max(r_eq, d / 2.0), 1.5 * d) + d / 2.0
        c = p.centroid
        return shapely.Point(c.x, c.y).buffer(r, quad_segs=8), 2.0 * r, 2.0 * r_eq
    w = 2.0 * p.area / p.length if p.length > 0 else 0.0
    return p.buffer(max(0.0, (lw - w) / 2.0), quad_segs=8), lw, w


def _merge_overlapping(kept: list, wide: list, profile: ProcessProfile, clearance_mm: Optional[float] = None):
    """Widened contours whose footprints overlap (each other, or a printed section) → one region each.  Returns
    (kept sections not merged, widened contours not merged, merged regions, n widened merged, needs)."""
    if not wide:
        return kept, wide, [], 0, []
    beads = [_bead(p, profile) for p in wide]
    geoms = [b[0] for b in beads] + list(kept)
    nw = len(wide)
    tree = shapely.STRtree(geoms)
    a, b = tree.query(geoms, predicate="intersects")
    parent = list(range(len(geoms)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    linked = False
    for i, j in zip(a.tolist(), b.tolist()):
        if i >= j or (i >= nw and j >= nw):          # each pair once; two printed sections never merge here
            continue
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            linked = True
    if not linked:
        return kept, wide, [], 0, []
    groups: dict = defaultdict(list)
    for i in range(len(geoms)):
        groups[find(i)].append(i)
    out_kept, out_wide, merged, n_merged, needs = [], [], [], 0, []
    lw_c = profile.clearance_mm if clearance_mm is None else clearance_mm
    for members in groups.values():
        if len(members) == 1:
            i = members[0]
            (out_wide if i < nw else out_kept).append(wide[i] if i < nw else kept[i - nw])
            continue
        w_idx = [i for i in members if i < nw]
        n_merged += len(w_idx)
        region = _union([geoms[i] for i in members])
        merged += [q for q in shapely.get_parts(region) if q.geom_type == "Polygon" and q.area > 0]
        # the size that keeps each merged feature apart from its nearest neighbour in the group (est., ours):
        # centre distance ≈ edge gap + design width; footprint width fp constant while the feature is sub-trace
        design = [wide[i] if i < nw else kept[i - nw] for i in members]
        dtree = shapely.STRtree(design)
        for pos, i in enumerate(members):
            if i >= nw:
                continue
            idx, dist = dtree.query_nearest(design[pos], exclusive=True, return_distance=True, all_matches=False)
            if len(dist) == 0:
                continue
            _, fp, w = beads[i]
            pitch = float(dist[0]) + w
            if pitch > 0:
                needs.append(((lw_c + fp) / pitch, wide[i].area))
    return out_kept, out_wide, merged, n_merged, needs


def apply_widen(layers: list, profile: ProcessProfile) -> dict:
    """Put the min-trace filter's contours back into each layer as widened features (in place).  Returns the totals:
    ``features``, ``layers``, ``area_mm2``, ``noise``, ``min_width_um`` / ``max_width_um`` (2·area / perimeter of
    the widened sections — their mean width), ``unrecovered`` (dropped contours the fast engine could not assemble
    into polygons: still dropped)."""
    noise_area = (profile.droplet_mm * NOISE_SIDE_DROPLETS) ** 2
    c_mm = profile.clearance_at_mm(max(1, len(layers)))       # v0.7: the clearance for a stack this tall
    n_feat = n_lay = n_noise = n_lost = n_merged = n_regions = 0
    area = 0.0
    widths: list[float] = []
    for L in layers:
        poll()  # a stop point per layer: the user's stop only
        gone = list(getattr(L, "dropped_polygons", None) or [])
        n_counted = int(L.dropped_subtrace)
        keep = [p for p in gone if p.area >= noise_area and not p.is_empty]
        noise = [p for p in gone if not (p.area >= noise_area and not p.is_empty)]
        L.widened_polygons = keep
        L.widened_area_mm2 = float(sum(p.area for p in keep))
        if keep:
            k_out, w_out, merged, n_m, needs = _merge_overlapping(list(L.polygons), keep, profile, c_mm)
            L.polygons = _canonical(k_out + w_out + merged)
            L.merged_polygons, L.merged_features, L.merge_needs = merged, n_m, needs
            n_lay += 1
            n_feat += len(keep)
            n_merged += n_m
            n_regions += len(merged)
            area += L.widened_area_mm2
            widths += [2.0 * p.area / p.length for p in keep if p.length > 0]
        lost = max(0, n_counted - len(gone))        # counted but not assembled (fast-engine display fallback)
        L.unrecovered = lost                        # v1.1: flagged on the layer (`thin_wall_flags`)
        n_lost += lost
        n_noise += len(noise)
        L.dropped_polygons = noise
        L.dropped_subtrace = len(noise) + lost
        L.dropped_area_mm2 = max(0.0, float(L.dropped_area_mm2) - L.widened_area_mm2)
    return {"features": n_feat, "layers": n_lay, "area_mm2": area, "noise": n_noise, "unrecovered": n_lost,
            "merged_features": n_merged, "merged_regions": n_regions,
            "min_width_um": (min(widths) * 1000.0) if widths else None,
            "max_width_um": (max(widths) * 1000.0) if widths else None}


def strip_width(p) -> float:
    """Width (mm) of the strip with the same area A and perimeter P (ℓ + w = P / 2, ℓ · w = A; the smaller root) — exact
    for a straight or a curved strip, where 2A / P is low by its two ends; 2A / P for a compact shape (no real root)."""
    q, a = p.length / 4.0, p.area
    if q <= 0:
        return 0.0
    return q - math.sqrt(q * q - a) if q * q >= a else 2.0 * a / p.length


def _width_range(ps: list, strip: bool = False) -> str:
    """'≈a–b µm' of the mean widths (2·area / perimeter) of `ps`; `strip`: of their `strip_width`."""
    w = [(strip_width(p) if strip else 2.0 * p.area / p.length) * 1000.0 for p in ps if p.length > 0]
    if not w:
        return "sub-trace"
    return f"≈{min(w):.0f} µm" if max(w) - min(w) < 1.0 else f"≈{min(w):.0f}–{max(w):.0f} µm"


def _place(ps: list) -> tuple[float, float]:
    rp = max(ps, key=lambda p: p.area).representative_point()
    return float(rp.x), float(rp.y)


def widened_flags(layers: list, profile: ProcessProfile) -> list[Flag]:
    """One INFO flag per layer that prints widened features (the inspector explains the layer with it); v1.1: the
    thin walls of wider sections (`find_thin_walls`) are said in the same flag."""
    out: list[Flag] = []
    lw = profile.line_width_mm * 1000.0
    for L in layers:
        poll()  # a stop point per layer: the user's stop only
        ws = list(getattr(L, "widened_polygons", None) or [])
        tw = list(getattr(L, "thin_walls", None) or []) if getattr(L, "thin_walls_printed", False) else []
        if not ws and not tw:
            continue
        bits = []
        if ws:
            nm = int(getattr(L, "merged_features", 0) or 0)
            merged = (f"; {nm} of them sit closer than their traces and print merged into "
                      f"{len(L.merged_polygons)} region(s)" if nm else "")
            bits.append(f"{len(ws)} feature(s) thinner than the {profile.min_trace_um:g} µm min trace "
                        f"({_width_range(ws)} wide, {sum(p.area for p in ws) * 1e6:,.0f} µm²) print as one {lw:g} µm "
                        "trace along their centreline — wider than designed, same layout" + merged)
        if tw:
            bits.append(f"{len(tw)} thin wall(s) of a wider section ({_width_range(tw, True)} wide, "
                        f"{sum(p.area for p in tw) * 1e6:,.0f} µm² that no other path reaches) print as one {lw:g} µm "
                        "trace along their middle — wider than designed, same layout")
        # (v1.6 follow-up: the decision stays here, not in the flag's own text)
        out.append(Flag(Severity.INFO, "WIDENED", f"k={L.k}: " + "; ".join(bits), k=L.k, xy_mm=_place(ws or tw)))
    return out


# --------------------------------------------------------------------------- #
# v1.1: thin walls of a WIDER section (module doc, step 4)
# --------------------------------------------------------------------------- #
#: a part of a section that no bead or drop covers is a THIN WALL when (all [ASSUMED], ours):
#:  * it is no wider than one printed line (widest inscribed circle ≤ the line width);
#:  * it is wall-shaped: mean width (2·area / perimeter) ≥ THIN_WALL_MIN_FULLNESS × its widest width — the rounded
#:    corner a bead leaves inside a convex corner (a fill outline set half a line inside it) is a wedge, ≈ 0.35–0.41
#:    at ANY corner angle (90° … 30°), a wall stub ≥ 0.6 (Benchy at 500 µm: 0.61–0.79);
#:  * it is a branch that leaves the print: ≥ THIN_WALL_MIN_OUTLINE_SHARE of its outline is the design's contour — a
#:    strip along the edge of a deposit (a bead that stops a few µm short of a rounded tip, the arms of a section
#:    wider than its pillar drop all round) is ≈ ½ the deposit's edge and ½ the contour: the print's own resolution
#:    and the strut rule's choice, left as they are;
#:  * it has a centreline (`classify.wall_centrelines`: at least droplet / 2 long after the tip trim);
#:  * its section is not a strut: classify prints a strut as ONE drop per layer whatever its section
#:    (point-wise particle drops; blind b04: a 10° strut's 230 µm section is still one Arc per layer), and the
#:    drop column is its print — a section with no path of its own and a pillar drop on it is left as it is;
#:  * it is at least THIN_WALL_MIN_WIDTH_DROPLETS droplets wide at its widest, or its centreline is at least one line
#:    width long — a smaller nub next to a printed bead (Benchy: 52 µm², 3.7 µm wide) is below the print's resolution:
#:    one trace (a 55 µm bead) would add far more than it keeps.
THIN_WALL_MIN_FULLNESS = 0.5
THIN_WALL_MIN_OUTLINE_SHARE = 2.0 / 3.0
THIN_WALL_MIN_WIDTH_DROPLETS = 0.25
#: a thin wall (first three tests) with no centreline (the medial-axis search failed) is reported as NOT printed when
#: its long side is at least this many line widths (shorter: a tab smaller than a bead) [ASSUMED] (ours)
THIN_WALL_LOST_MIN_LINES = 2.0
#: 1.7a (P-9, never dropped silently): a layer whose sections are left under no bead or drop — the
#: uncovered pieces `thin_wall_pieces` does not take (no thin wall, not lost: e.g. gear teeth narrower than one line
#: outside the inset outline, wedge-shaped) — by at least this share of their area gets a WARN SUBTRACE with the area
#: and the place.  The pieces cannot be told from the rounded corners a bead leaves at a sharp tip by their shape (both
#: ≈ 0.45 mean / widest width, ≈ 0.7–0.85 of their outline on the contour, ours); v1.1 calls those the print's own
#: resolution, no flag (test_v11_s1: a 20° tip loses 6.1 % of its layer, a five-point star 6.3 %; a 300 µm square
#: 0.7 %; ours), so the share starts above them; `SYNTH_v160_gear` at 100 µm: 16.7 % (ours) [ASSUMED]
UNCOVERED_WARN_SHARE = 0.10
#: a piece counts toward that share only when it is a feature, not the bead's own edge: its mean width (`strip_width`)
#: is at least this many droplet diameters (15 µm at preset 300).  The gear's teeth are ≈21 µm; the strips a bead leaves
#: along an edge are ≈3–8 µm (window wall, bracket, arch; ours) [ASSUMED, for the maintainer to confirm]
UNCOVERED_MIN_WIDTH_DROPLETS = 0.5
_SECTION_ID = re.compile(r"^[A-Za-z]+(\d+)_(\d+)(?:_|$)")      # = rules.constraints._SLICER_PATH_ID


@dataclass
class ThinWallPiece:
    k: int
    section: int            # index of the section in SliceLayer.polygons
    poly: Polygon           # the part of the section no bead / drop covers
    lines: list             # its centreline(s) (one trace each; empty = not traced)
    failed: str = ""        # the centreline search raised: its error ("Name: first line"), else ""


def thin_wall_pieces(L, paths: list, cols: list, profile: ProcessProfile,
                     cache: Optional[dict] = None, left: Optional[list] = None) -> tuple[list, list]:
    """(walls, lost) of ONE layer: `ThinWallPiece`s of the parts of its sections that no bead (path ⊕ line width / 2)
    or drop (pillar arc: a disc of stroke / 2 + ArcR − droplet / 2, `cols` = [(x, y, ArcR)]) covers and that pass the THIN_WALL
    tests (`walls`), or pass all but the centreline one and are ≥ THIN_WALL_LOST_MIN_LINES line widths long (`lost`).
    `paths` = the layer's PathFeatures (ids of the sliced form `X<k>_<section>…`); `cache` (optional dict) keeps the
    centrelines of pieces already seen (same piece, same lines).  `left` (optional list, row Q): receives the other
    uncovered pieces — neither noise nor a wall nor lost — that nothing prints (`thin_wall_flags` says so)."""
    from ..rules.constraints import _path_geom
    from .classify import SUBDROPLET_MAX_POINTS, simplify_tolerance_mm, wall_centrelines
    from .slice import polygon_mrr_dims
    polys = list(L.polygons or [])
    if not polys:
        return [], []
    d, lw = profile.droplet_mm, profile.line_width_mm
    r = lw / 2.0
    noise = (d * NOISE_SIDE_DROPLETS) ** 2
    tol = simplify_tolerance_mm(profile)
    eps = max(2.0 * tol, d * NOISE_SIDE_DROPLETS)                      # outline simplification slivers
    own: dict = defaultdict(list)
    for pf in paths:
        m = _SECTION_ID.match(pf.id or "")
        if m and int(m.group(1)) == L.k:
            own[int(m.group(2))].append(pf)
    lines = [_path_geom(pf) for pf in paths]
    beads: dict = {}
    ltree = shapely.STRtree(lines) if lines else None
    discs = [shapely.Point(x, y).buffer(printed_arc_radius_mm(R, d, profile.arc_stroke_mm), quad_segs=8)   # v1.6 M1
             for (x, y, R) in cols]
    dtree = shapely.STRtree(discs) if discs else None
    walls, lost = [], []
    for i, P in enumerate(polys):
        mine = own.get(i, [])
        x0, y0, x1, y1 = P.bounds
        if not mine and any(x0 - R - d <= x <= x1 + R + d and y0 - R - d <= y <= y1 + R + d for (x, y, R) in cols):
            continue                                  # a strut (classify R1): one drop per layer, the drop column is
            #                                           its print in 3D (a leaning strut's long section included)
        box = shapely.box(x0 - r, y0 - r, x1 + r, y1 + r)
        cover = []
        if ltree is not None:
            for j in ltree.query(box).tolist():
                if j not in beads:
                    beads[j] = lines[j].buffer(r, quad_segs=8)
                cover.append(beads[j])
        if dtree is not None:
            cover += [discs[j] for j in dtree.query(box).tolist()]
        miss = _uncovered(P, cover)
        if miss.is_empty or miss.area < noise:
            continue
        # drop the slivers of the outline simplification (mitre joins: no new arc vertices), then simplify by half the
        # path tolerance — the medial-axis search time grows with the vertex count (Benchy: ×3.4 faster)
        miss = miss.buffer(-eps, join_style="mitre").buffer(eps, join_style="mitre").simplify(tol / 2.0)
        contour = None
        for q in shapely.get_parts(miss):
            if q.geom_type != "Polygon" or q.area < noise or q.length <= 0:
                continue
            mic = _opening(q)
            if mic <= 0 or mic > lw * (1.0 + 1e-6) or 2.0 * q.area / q.length < THIN_WALL_MIN_FULLNESS * mic:
                if left is not None:
                    left.append(q)
                continue                              # wider than one line, or a bead's corner
            if contour is None:
                contour = P.boundary.buffer(2.0 * eps, quad_segs=2)
            if q.boundary.intersection(contour).length < THIN_WALL_MIN_OUTLINE_SHARE * q.length:
                if left is not None:
                    left.append(q)
                continue                              # a strip along a deposit's edge, not a branch
            short, long_ = polygon_mrr_dims(q)
            if long_ < d / 2.0 or (long_ - mic < d / 2.0 and q.area >= 0.5 * short * long_):
                if left is not None:
                    left.append(q)
                continue                              # a tab, not curved: its medial axis (≈ long − width) is under
                #                                       droplet / 2, so no centreline (`_medial_paths` drops it)
            key = shapely.to_wkb(q, output_dimension=2)
            cl = cache.get(key) if cache is not None else None
            failed = (cache.get((key, "failed"), "") if cache is not None else "") if cl is not None else ""
            if cl is None:                            # identical pieces repeat on the layers of a prismatic part
                thin = 2.0 * q.area / q.length < d
                errs: list = []
                cl = wall_centrelines(q, d, line_width_mm=lw, max_points=SUBDROPLET_MAX_POINTS if thin else 3000,
                                      errors=errs)
                cl = [v for v in cl if len(v) >= 2]
                if errs:                              # 1.9: the search raised — said, whatever the piece's size
                    said = (str(errs[0]).splitlines() or [""])[0]
                    failed = errs[0].__class__.__name__ + (": " + said if said else "")
                if cache is not None:
                    cache[key] = cl
                    if failed:
                        cache[(key, "failed")] = failed
            if failed:
                (walls if cl else lost).append(ThinWallPiece(L.k, i, q, cl, failed))
                continue
            if cl and mic < THIN_WALL_MIN_WIDTH_DROPLETS * d and sum(LineString(v).length for v in cl) < lw:
                if left is not None:
                    left.append(q)
                continue                              # a nub below the print's resolution
            if cl:
                walls.append(ThinWallPiece(L.k, i, q, cl))
            elif long_ >= THIN_WALL_LOST_MIN_LINES * lw:
                lost.append(ThinWallPiece(L.k, i, q, []))
            elif left is not None:
                left.append(q)
    return walls, lost


def find_thin_walls(layers: list, paths: list, columns: list, profile: ProcessProfile, *,
                    widen: bool = True) -> tuple[list, dict]:
    """Step 4 of the module doc on every layer: (new PathFeatures — empty when `widen` is False —, totals).  Sets on
    each layer ``thin_walls`` (the walls: traced with `widen`, skipped without), ``thin_walls_printed`` and
    ``thin_walls_lost`` (no centreline found: not printed).  Totals keys only when something was found (``thin_walls``,
    ``thin_wall_layers``, ``thin_wall_area_mm2``, ``thin_wall_paths``, ``thin_wall_min_width_um`` /
    ``thin_wall_max_width_um``, ``thin_walls_lost``, ``thin_walls_lost_area_mm2``)."""
    from .classify import _closed_ring_feature, _open_path, ring_tolerance_mm, simplify_tolerance_mm
    tol, ring_tol, d = simplify_tolerance_mm(profile), ring_tolerance_mm(profile), profile.droplet_mm
    by_k: dict = defaultdict(list)
    for pf in paths:
        by_k[pf.k].append(pf)
    cols_k: dict = defaultdict(list)
    for c in columns:
        for (k, x, y) in c.centers:
            cols_k[k].append((float(x), float(y), float(c.radius_at(k))))     # v1.6: per layer
    new: list = []
    n_w = n_lay = n_lost = 0
    area = area_lost = 0.0
    widths: list = []
    cache: dict = {}
    store = reuse.active()

    def pieces(L_, paths_, cols_, profile_):          # (the run's `cache` only shares centreline lists, never a value)
        left_: list = []
        walls_, lost_ = thin_wall_pieces(L_, paths_, cols_, profile_, cache, left=left_)
        return walls_, lost_, left_
    for L in layers:
        poll()  # a stop point per layer: the user's stop only
        if store is not None:                       # layer k's result from its own inputs (INCREMENTAL_SLICE.md #10)
            walls, lost, left = store.call("thin walls: layer", pieces, L, by_k.get(L.k, []), cols_k.get(L.k, []),
                                           profile)
        else:
            left = []
            walls, lost = thin_wall_pieces(L, by_k.get(L.k, []), cols_k.get(L.k, []), profile, cache, left=left)
        L.uncovered_left = left                     # row Q: under no bead or drop, not taken (`thin_wall_flags`)
        L.thin_walls = [w.poly for w in walls]
        L.thin_walls_printed = bool(widen)
        L.thin_walls_lost = [w.poly for w in lost if not w.failed]
        failed = [w for w in walls + lost if w.failed]
        if failed or getattr(L, "thin_walls_failed", None):     # 1.9: the pieces whose centreline search raised
            L.thin_walls_failed = failed
        if walls:
            n_lay += 1
            n_w += len(walls)
            area += sum(w.poly.area for w in walls)
            widths += [strip_width(w.poly) for w in walls if w.poly.length > 0]
        n_lost += len(lost)
        area_lost += sum(w.poly.area for w in lost)
        if not widen:
            continue
        j_of: dict = defaultdict(int)
        for w in walls:
            for v in w.lines:
                j = j_of[w.section]
                j_of[w.section] += 1
                pid = f"N{L.k}_{w.section}_{j}"
                if len(v) >= 4 and v[0] == v[-1]:
                    f = _closed_ring_feature(v, L.k, pid, ring_tol, tol, d)
                else:
                    f = _open_path(v, L.k, "wall", "PATH", pid, tol)
                if f is not None:
                    new.append(f)
    out: dict = {}
    if n_w:
        out.update(thin_walls=n_w, thin_wall_layers=n_lay, thin_wall_area_mm2=area, thin_wall_paths=len(new),
                   thin_wall_min_width_um=min(widths) * 1000.0 if widths else None,
                   thin_wall_max_width_um=max(widths) * 1000.0 if widths else None)
    if n_lost:
        out.update(thin_walls_lost=n_lost, thin_walls_lost_area_mm2=area_lost)
    return new, out


def insert_by_layer(paths: list, new: list) -> list:
    """`paths` with `new` placed after the existing paths of their layer (the plan's paths run layer by layer)."""
    if not new:
        return paths
    ks = [pf.k for pf in paths]
    if any(a > b for a, b in zip(ks, ks[1:])):
        return list(paths) + list(new)
    return sorted(list(paths) + list(new), key=lambda pf: pf.k)          # stable: existing first within a layer


def thin_wall_flags(layers: list, profile: ProcessProfile) -> list[Flag]:
    """No silent loss (v1.1): a WARN SUBTRACE on every layer that leaves a thin wall unprinted — skipped because
    widening is off, or no centreline found — or lost a sub-trace contour the fast engine could not rebuild
    (`apply_widen`'s ``unrecovered``), with the area and the place; and (row Q) on every layer whose sections are left
    under no bead or drop by `UNCOVERED_WARN_SHARE` or more (``uncovered_left`` of `find_thin_walls`, the pieces at
    least `UNCOVERED_MIN_WIDTH_DROPLETS` droplets wide)."""
    out: list[Flag] = []
    lw = profile.line_width_mm * 1000.0
    for L in layers:
        poll()  # a stop point per layer: the user's stop only
        tw = list(getattr(L, "thin_walls", None) or [])
        if tw and not getattr(L, "thin_walls_printed", True):
            out.append(Flag(Severity.WARN, "SUBTRACE",
                            f"k={L.k}: {len(tw)} thin wall(s) of a wider section ({_width_range(tw, True)} wide, "
                            f"{sum(p.area for p in tw) * 1e6:,.0f} µm²) are narrower than the {lw:g} µm printed line "
                            "and are SKIPPED — not printed (widening is off: Settings › Rules & paths › Widen features "
                            "thinner than one trace prints each as one trace)", k=L.k, xy_mm=_place(tw)))
        gone = list(getattr(L, "thin_walls_lost", None) or [])
        if gone:
            out.append(Flag(Severity.WARN, "SUBTRACE",
                            f"k={L.k}: {len(gone)} thin wall(s) of a wider section ({_width_range(gone, True)} wide, "
                            f"{sum(p.area for p in gone) * 1e6:,.0f} µm²) have no centreline to trace and are NOT "
                            "printed", k=L.k, xy_mm=_place(gone)))
        by_sec: dict = defaultdict(list)            # 1.9: a centreline search that raised is named, section by section
        for w in getattr(L, "thin_walls_failed", None) or []:
            by_sec[w.section].append(w)
        for sec, ws in sorted(by_sec.items()):
            polys = [w.poly for w in ws]
            xy = _place(polys)
            traced = all(w.lines for w in ws)
            out.append(Flag(Severity.WARN, "SUBTRACE",
                            f"k={L.k}: the centreline search stopped with an error ({ws[0].failed}) on {len(ws)} thin "
                            f"wall(s) of section {sec} ({_width_range(polys, True)} wide, "
                            f"{sum(p.area for p in polys) * 1e6:,.0f} µm², near ({xy[0] * 1000:.0f}, "
                            f"{xy[1] * 1000:.0f}) µm), a defect of the program: "
                            + ("traced along a ring rebuilt from its outline only; a branch leaving that ring is NOT "
                               "printed" if traced else "NOT printed"), k=L.k, xy_mm=xy))
        left = [q for q in (getattr(L, "uncovered_left", None) or [])
                if strip_width(q) >= UNCOVERED_MIN_WIDTH_DROPLETS * profile.droplet_mm]
        a_left = sum(p.area for p in left)
        a_sec = sum(P.area for P in (L.polygons or []))
        if left and a_sec > 0 and a_left >= UNCOVERED_WARN_SHARE * a_sec * (1.0 - 1e-9):
            xy = _place(left)
            out.append(Flag(Severity.WARN, "SUBTRACE",
                            f"k={L.k}: {len(left)} part(s) of the section ({a_left * 1e6:,.0f} µm², "
                            f"{a_left / a_sec:.1%} of it, {_width_range(left, True)} wide) are under no bead or drop "
                            f"and are NOT printed (≥ {UNCOVERED_WARN_SHARE:.0%} [ASSUMED]); largest near "
                            f"({xy[0] * 1000:.0f}, {xy[1] * 1000:.0f}) µm", k=L.k, xy_mm=xy))
        n_un = int(getattr(L, "unrecovered", 0) or 0)
        if n_un:
            lc = list(getattr(L, "lost_contours", None) or [])
            a_mm2 = sum(a for a, _, _ in lc) if lc else float(getattr(L, "dropped_area_mm2", 0.0) or 0.0)
            xy = None
            if lc:
                _, x, y = max(lc, key=lambda t: t[0])
                xy = (float(x), float(y))
            where = f" near ({xy[0] * 1000:.0f}, {xy[1] * 1000:.0f}) µm" if xy else ""
            out.append(Flag(Severity.WARN, "SUBTRACE",
                            f"k={L.k}: {n_un} contour(s) narrower than the {profile.min_trace_um:g} µm min trace "
                            f"(≈{a_mm2 * 1e6:,.0f} µm²{where}) could not be rebuilt from the mesh's slice for "
                            "widening and are NOT printed", k=L.k, xy_mm=xy))
    return out


_TRACE_ID = re.compile(r"^N(\d+)_(\d+)_\d+$")                     # the ids `find_thin_walls` gives its traces


def _design_gap(a, b, P, hw_a: float, hw_b: float, clr: float, step: float, eps: float,
                Pb=None, bufs: Optional[dict] = None) -> Optional[float]:
    """The smallest edge gap below `clr` between the centrelines `a` and `b` of ONE section `P` across a design gap —
    where the shortest segment between them leaves the section and the section, cut to the segment's neighbourhood
    (the segment grown by its own length), does not join its two ends: a slot or a hole between them.  The concave
    corner at a branch's root, where the trace and the section's other paths are one deposit, is not one (Benchy at
    500 µm: 164 such corner pairs at 300, none across a gap).  Sampled every `step` along both, from each to the
    other; None when there is none.  `Pb` (optional): `P` grown by `eps`, prepared (one per section).  `bufs`
    (optional): a dict the caller keeps for one layer of its search — each centreline grown by the reach is made once
    there ({(id, reach): geometry}; the caller holds the centrelines, so no id is reused) and taken again for the
    next pair: the same buffer of the same geometry."""
    best = None
    reach = clr + hw_a + hw_b
    if a.distance(b) >= reach:
        return None
    if Pb is None:
        Pb = P.buffer(eps)
        shapely.prepare(Pb)
    for src, dst in ((a, b), (b, a)):
        if bufs is None:
            grown = dst.buffer(reach, quad_segs=4)
        else:
            grown = bufs.get((id(dst), reach))
            if grown is None:
                grown = bufs[(id(dst), reach)] = dst.buffer(reach, quad_segs=4)
        near = src.intersection(grown)
        if near.is_empty:
            continue
        if near.length <= 0:
            pts = np.array(list(shapely.get_parts(near)), dtype=object)
        else:
            pts = np.array([q.interpolate(t) for q in shapely.get_parts(near) if q.length > 0
                            for t in np.linspace(0.0, q.length, max(2, int(math.ceil(q.length / step)) + 1))],
                           dtype=object)
        if not len(pts):
            continue
        segs = shapely.shortest_line(pts, dst)
        dist = shapely.length(segs)
        gap = dist - hw_a - hw_b
        cand = np.nonzero((gap < clr) & (dist > eps))[0]
        if not len(cand):
            continue
        cand = cand[~shapely.covers(Pb, segs[cand])]              # the segment leaves the section
        for j in cand[np.argsort(gap[cand], kind="stable")].tolist():
            if best is not None and gap[j] >= best:
                break                                 # rising gaps: the rest cannot be smaller
            seg, p0 = segs[j], pts[j]
            q0 = shapely.get_point(seg, -1)
            local = P.intersection(seg.buffer(max(float(dist[j]), step), quad_segs=4))
            part = [g for g in shapely.get_parts(local) if g.distance(p0) <= eps]
            if part and part[0].distance(q0) <= eps:
                continue                              # joined inside the section near the segment: one deposit
            best = float(gap[j])
            break
    return best


def thin_wall_clearance_flags(plan) -> list[Flag]:
    """v1.1: CLEARANCE for the thin-wall traces (`find_thin_walls`, ids N<k>_<i>_<j>) where
    `rules.constraints.check_path_clearance` cannot see them:

    1. a trace of a section WITH outline paths, against every other feature of its layer — that check represents such
       a feature by its outlines (its fill lies inside them), and a trace lies outside them, on a branch the fill
       outline does not reach (Benchy at 500 µm: the traced hull arms 13.6 µm edge to edge from the cabin's walls at
       300, 2.6 µm from the stern's at 300-LFP, unflagged).  The other feature counts with all its deposits (its paths,
       its traces; a pillar = a disc of its arc radius);
    2. a trace against the other paths of its OWN section across a design gap of that section (`_design_gap`: a slot
       or a hole between them; one feature is never checked against itself there).

    The same severity (WARN), wording, edge gap (centreline distance − both half-widths: bead = line width, pillar =
    arc radius), clearance (`path_clearance_mm`) and layer-run merging as that check.  A pair it already flags — the
    section's outlines within the clearance of the same feature on that layer — and a designed junction are left to
    it."""
    from ..rules.constraints import (MAX_PATH_CLEARANCE_FLAGS, _bbox_touch, _path_geom, by_layer_clearance,
                                     clearance_text, clearance_text_all, designed_junctions, path_clearance_mm,
                                     path_feature_key)
    kset = {pf.k for pf in plan.paths if _TRACE_ID.match(pf.id or "") and int(_TRACE_ID.match(pf.id).group(1)) == pf.k}
    if not kset:
        return []
    p = plan.profile
    clr, clr_txt = path_clearance_mm(plan), clearance_text(plan)
    per_k = by_layer_clearance(plan)               # switch on: the clearance at each layer's stack height
    if per_k:
        clr_txt = clearance_text_all(plan)
    hw = p.line_width_mm / 2.0
    step, eps = p.droplet_mm / 4.0, 1e-4
    designed = designed_junctions(plan)
    lay = {L.k: L for L in plan.layers}
    by_k: dict = defaultdict(list)
    for pf in plan.paths:
        if pf.k in kset:
            by_k[pf.k].append(pf)
    cols_by_k: dict = defaultdict(list)
    for c in plan.columns:
        for (k, x, y) in c.centers:
            if k in kset:
                cols_by_k[k].append((c.id, float(x), float(y), float(c.radius_at(k))))   # v1.6

    def rep(mem, geo):
        outl = [m for m in mem if m.kind == "outline"]
        return _union([geo[id(m)] for m in (outl or mem)])

    runs: list = []
    active: list = []
    for k in sorted(kset):
        poll()  # a stop point per layer: the user's stop only
        if per_k:
            clr = path_clearance_mm(plan, k)
        geo = {id(pf): _path_geom(pf) for pf in by_k[k]}
        bufs: dict = {}                               # this layer's centrelines grown by the reach (`_design_gap`)
        groups: dict = defaultdict(list)
        for pf in by_k[k]:
            groups[path_feature_key(plan, pf)].append(pf)
        reps: dict = {}
        found: dict = {}                              # unordered feature pair → (gap, a, b, col_b, geom_a, geom_b)

        def note(pair, gap, a, b, col_b, ga, gb):
            if pair not in found or gap < found[pair][0]:
                found[pair] = (gap, a, b, col_b, ga, gb)

        all_paths = list(by_k[k])
        tree = shapely.STRtree([geo[id(pf)] for pf in all_paths])
        cols = cols_by_k.get(k, [])
        ctree = shapely.STRtree([shapely.Point(x, y) for (_, x, y, _) in cols]) if cols else None
        for key, mem in groups.items():
            trs = [m for m in mem if _TRACE_ID.match(m.id or "") and int(_TRACE_ID.match(m.id).group(1)) == k]
            if not trs:
                continue
            i = int(_TRACE_ID.match(trs[0].id).group(2))
            P = lay[k].polygons[i] if k in lay and i < len(lay[k].polygons) else None
            if P is not None:                         # 2. its own section, across a design gap
                Pb = P.buffer(eps)
                shapely.prepare(Pb)
                for a_i, t in enumerate(trs):
                    for o in mem:
                        if o is t or (o in trs and trs.index(o) < a_i):
                            continue
                        g = _design_gap(geo[id(t)], geo[id(o)], P, hw, hw, clr, step, eps, Pb, bufs)
                        if g is not None:                 # one per trace: its closest path across the gap
                            note((t.id, key), g, t, o, None, geo[id(t)], geo[id(o)])
            if not any(m.kind == "outline" for m in mem):
                continue                              # the CLEARANCE check sees these traces with their section
            if key not in reps:
                reps[key] = rep(mem, geo)
            ids_a = [m.id for m in mem if m.id]
            for t in trs:                             # 1. every other feature of the layer
                gt = geo[id(t)]
                x0, y0, x1, y1 = gt.bounds
                r_ = clr + 2.0 * hw
                for j in tree.query(shapely.box(x0 - r_, y0 - r_, x1 + r_, y1 + r_)).tolist():
                    o = all_paths[j]
                    key2 = path_feature_key(plan, o)
                    if key2 == key:
                        continue
                    g = gt.distance(geo[id(o)]) - 2.0 * hw
                    if g >= clr:
                        continue
                    if key2 not in reps:
                        reps[key2] = rep(groups[key2], geo)
                    if reps[key].distance(reps[key2]) - 2.0 * hw < clr:
                        continue                      # the CLEARANCE check flags this pair already
                    if designed and any(((a_, b_) if a_ <= b_ else (b_, a_)) in designed
                                        for a_ in ids_a for b_ in (m.id for m in groups[key2] if m.id)):
                        continue
                    note(tuple(sorted((key, key2))), g, t, o, None, gt, geo[id(o)])
                if ctree is None:
                    continue
                rmax = clr + hw + max(R for (_, _, _, R) in cols)
                for j in ctree.query(shapely.box(x0 - rmax, y0 - rmax, x1 + rmax, y1 + rmax)).tolist():
                    cid, x, y, R = cols[j]
                    pt = shapely.Point(x, y)
                    g = gt.distance(pt) - hw - R
                    if g >= clr or reps[key].distance(pt) - hw - R < clr:
                        continue
                    if designed and any(((a_, cid) if a_ <= cid else (cid, a_)) in designed for a_ in ids_a):
                        continue
                    note(tuple(sorted((key, cid))), g, t, cid, cid, gt, pt)
        new_active: list = []
        used: set = set()
        for (g, a, b, col_b, ga, gb) in sorted(found.values(), key=lambda v: (v[1].id, str(v[3] or v[2].id))):
            la, lb = a.id, (col_b or b.id)
            ba, bb = tuple(ga.bounds), tuple(gb.bounds)
            run = None
            for R in active:
                if id(R) in used or R["k_last"] != k - 1:
                    continue
                ok_a = _bbox_touch(ba, R["bbox"][0], hw)
                ok_b = (col_b == R["col"]) if (col_b or R["col"]) else _bbox_touch(bb, R["bbox"][1], hw)
                if ok_a and ok_b:
                    run = R
                    R["bbox"] = (ba, bb)
                    break
            if run is None:
                line = shapely.shortest_line(ga, gb)
                (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
                run = {"k0": k, "ids": (la, lb), "col": col_b, "bbox": (ba, bb), "gap0": g, "gap_min": g, "k_min": k,
                       "xy": ((x0 + x1) / 2.0, (y0 + y1) / 2.0), "n": 0, "k_last": k,
                       "kinds": ("path", "pillar" if col_b else "path")}
                runs.append(run)
            used.add(id(run))
            run["n"] += 1
            run["k_last"] = k
            if g < run["gap_min"]:
                run["gap_min"], run["k_min"] = g, k
            new_active.append(run)
        active = new_active

    runs.sort(key=lambda R: (R["k0"], tuple(sorted(R["ids"]))))
    flags: list[Flag] = []
    for R in runs[:MAX_PATH_CLEARANCE_FLAGS]:
        ids = tuple(sorted(R["ids"]))
        what = "–".join(sorted(R["kinds"]))
        span = (f"on {R['n']} layer(s) k={R['k0']}–{R['k_last']}" if R["n"] > 1 else "on this layer only")
        flags.append(Flag(Severity.WARN, "CLEARANCE",
                          f"{ids[0]}–{ids[1]}: {what} edge gap {R['gap0'] * 1000:.0f} µm < "
                          f"{clearance_text(plan, R['k0']) if per_k else clr_txt} "
                          f"at k={R['k0']} (overspray fuse risk); closest {R['gap_min'] * 1000:.0f} µm at "
                          f"k={R['k_min']}, {span} (edge gap (ours): bead = line width {p.line_width_mm * 1000:g} µm, "
                          f"pillar = its printed drop)",                    # v1.6, as rules.constraints
                          k=R["k0"], xy_mm=R["xy"], feature_id=ids[0], feature_ids=ids))
    if len(runs) > MAX_PATH_CLEARANCE_FLAGS:
        rest = runs[MAX_PATH_CLEARANCE_FLAGS:]
        flags.append(Flag(Severity.WARN, "CLEARANCE",
                          f"{len(runs)} pillar–path / path–path clearance conflicts < {clr_txt} of thin-wall traces in "
                          f"total; first {MAX_PATH_CLEARANCE_FLAGS} listed, {len(rest)} more from k={rest[0]['k0']} "
                          f"to k={max(R['k_last'] for R in rest)} (edge gap (ours))",
                          k=rest[0]["k0"]))
    return flags


def _opening(g) -> float:
    """Widest inscribed circle diameter of a (multi)polygon, mm (0 for empty)."""
    if g is None or g.is_empty:
        return 0.0
    best = 0.0
    for part in shapely.get_parts(g):
        if part.geom_type != "Polygon" or part.area <= 0:
            continue
        tol = max(math.sqrt(part.area) * 1e-3, 1e-9)
        best = max(best, 2.0 * float(shapely.maximum_inscribed_circle(part, tol).length))
    return best


def _status(w: float, profile: ProcessProfile, clearance_mm: Optional[float] = None) -> str:
    if w < profile.min_trace_mm:
        return "closed"
    if w < (profile.clearance_mm if clearance_mm is None else clearance_mm):
        return "narrow"
    return "ok"


#: a layer whose printed-over gaps (holes narrower than the min trace) are at least this share of its design area is
#: WARN (the pattern is visibly lost); below it the closed gaps are INFO — the same share as the DROPPED rule
#: (pipeline.DROPPED_LAYER_WARN_SHARE) [ASSUMED]
GAP_LAYER_WARN_SHARE = 0.05
#: the size suggestion keeps this share of the flagged gap AREA open (the min-printable-scale rule keeps 95 % of the
#: contour area) [ASSUMED]
KEEP_GAP_AREA_SHARE = 0.95


def _needed(w_gap: float, w_stroke: float, profile: ProcessProfile, intrusion: Optional[float] = None,
            clearance_mm: Optional[float] = None) -> Optional[float]:
    """× the current size at which a gap of opening w_gap between strokes of mean width w_stroke stays ≥ clearance:
    thin strokes (< 2 droplets, printed as one centred trace) → (clearance + L) / (gap + stroke); thicker ones — a fill
    traces each hole's outline ON the hole contour, so the beads reach `intrusion` (default L: L/2 from each side)
    into the gap, independent of the size → (clearance + intrusion) / gap (est., ours)."""
    c, lw = (profile.clearance_mm if clearance_mm is None else clearance_mm), profile.line_width_mm
    if w_stroke < 2.0 * deposit_mm(profile):            # the wall rule's deposit size (`model.deposit_mm`)
        return (c + lw) / (w_gap + w_stroke) if (w_gap + w_stroke) > 0 else None
    intr = lw if intrusion is None else intrusion
    return (c + intr) / w_gap if w_gap > 0 else None


@dataclass
class GapLayer:
    k: int
    checked: int
    closed: int
    narrow: int
    keep_factor: Optional[float]           # × this size keeps every flagged gap of this layer at the clearance (est.)
    worst_xy: Optional[tuple[float, float]] = None
    min_open_um: Optional[float] = None    # smallest printed opening among the flagged gaps
    filled: int = 0                        # of `closed`: holes the slicer printed over (narrower than the min trace)
    closed_share: float = 0.0              # printed-over gap area / the layer's design area
    needs: list = field(default_factory=list, repr=False)   # [(factor, gap area mm²)] of the flagged gaps
    merged: int = 0                        # widened features merged (their traces overlap) on this layer
    regions: int = 0
    filled_gaps: list = field(default_factory=list, repr=False)   # the gaps printed over (polygons, mm)
    stroke_gaps: list = field(default_factory=list, repr=False)   # the gaps the one-trace strokes close (polygons, mm)
    narrow_gaps: list = field(default_factory=list, repr=False)   # the gaps narrowed below the clearance (polygons, mm)


@dataclass
class GapReport:
    layers: list[GapLayer] = field(default_factory=list)
    checked: int = 0
    closed: int = 0
    narrow: int = 0
    keep_factor: Optional[float] = None    # keeps KEEP_GAP_AREA_SHARE of the flagged gap area open (est.)
    keep_factor_all: Optional[float] = None    # keeps every flagged gap open (est.)
    merged: int = 0

    def as_dict(self) -> dict:
        bad = [g for g in self.layers if g.closed or g.narrow or g.merged]
        return {"gaps_checked": self.checked, "gaps_closed": self.closed, "gaps_narrowed": self.narrow,
                "gaps_printed_over": sum(g.filled for g in self.layers),
                "layers_with_gap_changes": len(bad),
                "first_layer": bad[0].k if bad else None,
                "keep_gaps_factor": self.keep_factor, "keep_all_gaps_factor": self.keep_factor_all,
                "gaps_merged_features": self.merged}


def _footprint(plan, k: int, paths_by_k: dict, cols_by_k: dict):
    """(beads, centrelines): the beads of the paths (line width) and the discs of the pillar arcs (stroke / 2 + ArcR − droplet / 2) on
    layer k, and the path centrelines themselves."""
    from ..rules.constraints import _path_geom
    p = plan.profile
    lines = [_path_geom(pf) for pf in paths_by_k.get(k, [])]
    geoms = [g.buffer(p.line_width_mm / 2.0, quad_segs=8) for g in lines]
    geoms += [shapely.Point(x, y).buffer(printed_arc_radius_mm(r, p.droplet_mm, p.arc_stroke_mm), quad_segs=8)  # M1
              for (x, y, r) in cols_by_k.get(k, [])]
    return geoms, lines


def _measure_layer(L, plan, paths_by_k: dict, cols_by_k: dict, c_mm: Optional[float] = None) -> GapLayer:
    p: ProcessProfile = plan.profile
    if c_mm is None:
        c_mm = p.clearance_at_mm(max(1, plan.n_layers))     # v0.7: the clearance for features as tall as the plan
    noise = (p.droplet_mm * NOISE_SIDE_DROPLETS) ** 2
    parts = [q for q in shapely.get_parts(_union(list(L.polygons))) if q.geom_type == "Polygon"]
    filled = [h for h in (getattr(L, "filled_holes", None) or []) if h.area >= noise]
    # mean stroke width of each design part, with its printed-over holes put back (2·area / perimeter)
    ptree = shapely.STRtree(parts) if parts else None
    f_owner = []
    A = [q.area for q in parts]
    P = [q.length for q in parts]
    for h in filled:
        j = -1
        if ptree is not None:
            hits = ptree.query(h.representative_point(), predicate="within")
            j = int(hits[0]) if len(hits) else -1
        f_owner.append(j)
        if j >= 0:
            A[j] -= h.area
            P[j] += h.length
    w_part = [2.0 * a / pp if pp > 0 else 0.0 for a, pp in zip(A, P)]
    beads, lines = _footprint(plan, L.k, paths_by_k, cols_by_k)
    btree = shapely.STRtree(beads) if beads else None
    ltree = shapely.STRtree(lines) if lines else None
    from .slice import polygon_mrr_dims
    lw = p.line_width_mm
    big_hole = lw + c_mm
    gl = GapLayer(L.k, 0, 0, 0, None)
    worst_w = None
    design_area = sum(q.area for q in parts)
    for h, j in zip(filled, f_owner):                       # gaps the slicer printed over: closed
        gl.checked += 1
        gl.closed += 1
        gl.filled += 1
        gl.closed_share += h.area
        gl.filled_gaps.append(h)
        w_d = _opening(h)
        # printed over now; once the size opens it, a fill traces its outline ON the contour (beads L/2 into it from
        # each side) — the conservative case, whatever the strokes around it become (est.)
        f = _needed(w_d, math.inf, p, clearance_mm=c_mm)
        if f is not None:
            gl.needs.append((f, h.area))
        if worst_w is None or w_d < worst_w:
            worst_w = w_d
            rpt = h.representative_point()
            gl.worst_xy = (float(rpt.x), float(rpt.y))
            gl.min_open_um = 0.0
    for j, part in enumerate(parts):                         # open gaps: design opening vs printed opening
        for r in part.interiors:
            h = Polygon(r)
            if h.area < noise:
                continue
            gl.checked += 1
            if polygon_mrr_dims(h)[0] >= big_hole:      # wider than one line width + the clearance: stays open
                continue
            w_d = _opening(h)
            if btree is not None:
                near = btree.query(h, predicate="intersects")
                printed = h.difference(_union([beads[i] for i in near])) if len(near) else h
            else:
                printed = h
            w_p = _opening(printed)
            s_d, s_p = _status(w_d, p, c_mm), _status(w_p, p, c_mm)
            if _STATUS_RANK[s_p] <= _STATUS_RANK[s_d]:
                continue
            gl.closed += s_p == "closed"
            gl.narrow += s_p == "narrow"
            if s_p == "closed":
                gl.stroke_gaps.append(h)
            else:
                gl.narrow_gaps.append(h)
            f = None
            if ltree is not None and w_part[j] < 2.0 * deposit_mm(p):
                # the traces' centrelines across the gap's widest point: opening(f) = pitch·f − L ≥ clearance
                tol = max(math.sqrt(h.area) * 1e-3, 1e-9)
                ctr = shapely.get_point(shapely.maximum_inscribed_circle(h, tol), 0)
                _, dist = ltree.query_nearest(ctr, return_distance=True, all_matches=False)
                if len(dist) and dist[0] > 0:
                    f = (c_mm + lw) / (2.0 * float(dist[0]))
            if f is None:                        # measured intrusion of the beads (constant with size); closed → L
                f = _needed(w_d, w_part[j], p, intrusion=(w_d - w_p) if w_p > 0 else None, clearance_mm=c_mm)
            if f is not None:
                gl.needs.append((f, h.area))
            if gl.min_open_um is None or w_p * 1000.0 < gl.min_open_um:
                gl.min_open_um = w_p * 1000.0
                rpt = h.representative_point()
                gl.worst_xy = (float(rpt.x), float(rpt.y))
    gl.closed_share = gl.closed_share / design_area if design_area > 0 else 0.0
    gl.merged = int(getattr(L, "merged_features", 0) or 0)
    gl.regions = len(getattr(L, "merged_polygons", None) or [])
    gl.needs += list(getattr(L, "merge_needs", None) or [])
    gl.keep_factor = max((f for f, _ in gl.needs), default=None)
    return gl


def _area_quantile(needs: list, share: float) -> Optional[float]:
    """The smallest factor that keeps `share` of the flagged gap area open (area-weighted quantile)."""
    if not needs:
        return None
    needs = sorted(needs)
    total = sum(a for _, a in needs)
    run = 0.0
    for f, a in needs:
        run += a
        if run >= share * total - 1e-15:
            return f
    return needs[-1][0]


def _thin_with_holes(L, profile: ProcessProfile, clearance_mm: Optional[float] = None) -> bool:
    """A layer whose sections include a thin one (mean width 2·area/perimeter < 2 droplets: printed as one trace
    along its centreline) with holes, or a hole whose MRR short side is under one line width + the clearance (a fill
    traces each hole outline ON the contour: its bead reaches L/2 into the hole from each side) — the printed traces
    narrow the gaps there even without widening."""
    from .slice import polygon_mrr_dims
    lim = 2.0 * deposit_mm(profile)
    hole_lim = profile.line_width_mm + (profile.clearance_mm if clearance_mm is None else clearance_mm)
    for q in L.polygons:
        if not q.interiors:
            continue
        if q.length > 0 and 2.0 * q.area / q.length < lim:
            return True
        if any(polygon_mrr_dims(Polygon(r))[0] < hole_lim for r in q.interiors):
            return True
    return False


def _layer_signature(L, paths) -> str:
    """Same sections + same printed-over holes + same paths (to 1 nm, any ring start / order) → same gap result
    (the layers of an extruded part)."""
    import numpy as np
    h = hashlib.sha1()
    for geoms in (L.polygons, L.filled_holes or []):
        keys = sorted((round(g.area, 12), round(g.length, 9), round(g.centroid.x, 9), round(g.centroid.y, 9),
                       len(g.interiors) if g.geom_type == "Polygon" else 0) for g in geoms)
        h.update(repr(keys).encode())
        h.update(b"|")
    for pf in paths:
        h.update(np.round(np.asarray(pf.vertices, dtype=float), 6).tobytes())
        h.update(b";")
    return h.hexdigest()


def _warning_gaps(gl: GapLayer) -> list:
    """The closed gaps that make a layer's warning: those the one-trace strokes close, and the printed-over ones when
    they are at least `GAP_LAYER_WARN_SHARE` of the layer (below it they are information, not a warning)."""
    return list(gl.stroke_gaps) + (list(gl.filled_gaps) if gl.closed_share >= GAP_LAYER_WARN_SHARE else [])


def _no_new_gap(before: list, after: list) -> bool:
    """Every gap of `after` (a layer's warning gaps) continues one of `before` (the layer below's): it overlaps it with
    positive area (intersecting, not only touching — the body rule of `slice._polygon_bodies`).  A gap that ends is no
    new gap; a gap that starts is."""
    if not before or not after:
        return False
    A, B = np.array(before, dtype=object), np.array(after, dtype=object)
    ib, ia = shapely.STRtree(A).query(B, predicate="intersects")
    if not len(ib):
        return False
    keep = ~shapely.touches(B[ib], A[ia])
    return set(ib[keep].tolist()) == set(range(len(B)))


def _closed_only(gl: GapLayer, sev: Severity) -> bool:
    """A layer whose GAP warning is about closed gaps alone (no gap narrowed below the clearance, no merged lines)."""
    return sev == Severity.WARN and bool(_warning_gaps(gl)) and not gl.narrow and not gl.merged


def _narrowed_only(gl: GapLayer, sev: Severity) -> bool:
    """A layer whose GAP warning is about gaps narrowed below the clearance alone: no gap the strokes close, the
    printed-over ones under `GAP_LAYER_WARN_SHARE` of the layer (information), no merged lines — and every narrowed gap
    known by its outline."""
    return (sev == Severity.WARN and gl.narrow > 0 and len(gl.narrow_gaps) == gl.narrow and not _warning_gaps(gl)
            and not gl.merged)


def _run_kind(gl: GapLayer, sev: Severity) -> Optional[str]:
    """What a layer's warning is about when it may be part of a run: "closed" or "narrow"; None for any other layer
    (an INFO, a layer that both closes and narrows gaps, merged lines)."""
    if _closed_only(gl, sev):
        return "closed"
    if _narrowed_only(gl, sev):
        return "narrow"
    return None


def _run_gaps(gl: GapLayer, kind: str) -> list:
    """The gaps a run of `kind` follows from layer to layer."""
    return _warning_gaps(gl) if kind == "closed" else list(gl.narrow_gaps)


def _layer_text(gl: GapLayer, sev: Severity, facts: str) -> str:
    """A layer's own GAP line: its facts, the verdict on a warning, the size that keeps its gaps open."""
    return (facts + (" — the pattern is not kept" if sev == Severity.WARN else "")
            + (f"; ×{gl.keep_factor:.3g} this size keeps them open (est., ours)" if gl.keep_factor else ""))


def _gap_flags(found: list) -> list[Flag]:
    """The GAP flags of the layers with a finding (`found`: (GapLayer, severity, facts), in layer order).  A run of
    consecutive layers on which no new gap closes (`_warning_gaps`, `_no_new_gap`) and that warn of nothing else gets
    ONE warning, on its first layer, naming the run's layers; each other layer of the run keeps its own line as an
    INFO (the facts stay in the plan).  The same holds for a run of layers that narrow the same gaps below the
    clearance and warn of nothing else (`_narrowed_only`).  A run is of one kind: a layer that both closes and narrows
    gaps warns on its own, and a gap that narrows on one layer and closes on the next (or the reverse) starts a new
    warning, since its warning says something new.  Every flag of such a run carries, as facts, the run's first and last layer (``ajslice_gap_run``) and
    the warning its layer would have on its own (``ajslice_layer_warning``) — what reads a layer's gap verdict one
    layer at a time (`optimize.elements.fold_gaps`, `optimize.find_size.designed_check`) reads them, never the text.
    Any other layer: its own flag, as before."""
    out: list[Flag] = []
    i, n = 0, len(found)
    while i < n:
        gl, sev, facts = found[i]
        j = i
        kind = _run_kind(gl, sev)
        if kind is not None:
            while (j + 1 < n and found[j + 1][0].k == found[j][0].k + 1
                   and _run_kind(found[j + 1][0], found[j + 1][1]) == kind
                   and _no_new_gap(_run_gaps(found[j][0], kind), _run_gaps(found[j + 1][0], kind))):
                j += 1
        if j == i:
            out.append(Flag(sev, "GAP", _layer_text(gl, sev, facts), k=gl.k, xy_mm=gl.worst_xy))
            i += 1
            continue
        k0, k1 = gl.k, found[j][0].k
        factor = max((g.keep_factor for g, _, _ in found[i:j + 1] if g.keep_factor), default=None)
        same, verb = (("close", "closes") if kind == "closed" else ("narrow below the clearance", "narrows"))
        for m, (g, s, f) in enumerate(found[i:j + 1]):
            if m == 0:
                text = (f + f" — the pattern is not kept on layers {k0}–{k1} (the same gaps {same} on each, no new one: "
                        "one warning for the run)" + (f"; ×{factor:.3g} this size keeps them open (est., ours)"
                                                       if factor else ""))
                flag = Flag(Severity.WARN, "GAP", text, k=g.k, xy_mm=g.worst_xy)
            else:
                text = (f + f" — no new gap {verb} here (layers {k0}–{k1}: one warning, on layer {k0})"
                        + (f"; ×{g.keep_factor:.3g} this size keeps them open (est., ours)" if g.keep_factor else ""))
                flag = Flag(Severity.INFO, "GAP", text, k=g.k, xy_mm=g.worst_xy)
            flag.ajslice_gap_run = (k0, k1)
            flag.ajslice_layer_warning = _layer_text(g, s, f)
            out.append(flag)
        i = j + 1
    return out


def check_gaps(plan) -> tuple[GapReport, list[Flag]]:
    """GAP check of the layers with widened features or printed-over holes (module doc).  Identical layers (same
    sections, same paths) are measured once."""
    from ..rules.constraints import by_layer_clearance, path_clearance_mm
    p: ProcessProfile = plan.profile
    rep = GapReport()
    flags: list[Flag] = []
    c_mm = p.clearance_at_mm(max(1, plan.n_layers))
    per_k = by_layer_clearance(plan)                 # switch on: the clearance at each layer's stack height
    c_of = (lambda k: path_clearance_mm(plan, k)) if per_k else (lambda k: c_mm)
    todo = [L for L in plan.layers if getattr(L, "widened_polygons", None) or getattr(L, "filled_holes", None)
            or (getattr(L, "thin_walls", None) and getattr(L, "thin_walls_printed", False))   # v1.1: their traces
            or _thin_with_holes(L, p, c_of(L.k))]
    if not todo:
        return rep, flags
    ks = {L.k for L in todo}
    paths_by_k: dict = defaultdict(list)
    for pf in plan.paths:
        if pf.k in ks:
            paths_by_k[pf.k].append(pf)
    cols_by_k: dict = defaultdict(list)
    for c in plan.columns:
        for (k, x, y) in c.centers:
            if k in ks:
                cols_by_k[k].append((x, y, c.radius_at(k)))            # v1.6: per layer
    cache: dict = {}
    lw = p.line_width_mm
    needs_all: list = []
    found: list = []                     # (GapLayer, severity, the layer's facts) of each layer with a finding
    for L in todo:
        poll()  # a stop point per layer: the user's stop only
        sig = _layer_signature(L, paths_by_k.get(L.k, []))
        c_k = c_of(L.k)
        if per_k:                                    # the same layer at another stack height is measured again
            sig = (sig, c_k)
        g = cache.get(sig)
        if g is None:
            g = cache[sig] = _measure_layer(L, plan, paths_by_k, cols_by_k, c_k if per_k else None)
        gl = GapLayer(L.k, g.checked, g.closed, g.narrow, g.keep_factor, g.worst_xy, g.min_open_um, g.filled,
                      g.closed_share, g.needs, g.merged, g.regions, g.filled_gaps, g.stroke_gaps, g.narrow_gaps)
        rep.layers.append(gl)
        rep.checked += gl.checked
        rep.closed += gl.closed
        rep.narrow += gl.narrow
        needs_all += gl.needs
        widened_closed = gl.closed - gl.filled
        if not (gl.closed or gl.narrow or gl.merged):
            continue
        sev = (Severity.WARN if (widened_closed or gl.narrow or gl.merged or gl.closed_share >= GAP_LAYER_WARN_SHARE)
               else Severity.INFO)
        bits = []
        if gl.merged:
            bits.append(f"{gl.merged} thin feature(s) sit closer than their one-trace footprints and print merged into "
                        f"{gl.regions} region(s)")
        if gl.filled:
            bits.append(f"{gl.filled} gap(s) narrower than the {p.min_trace_um:g} µm min trace are printed over "
                        f"({gl.closed_share:.0%} of this layer's area)")
        if widened_closed:
            bits.append(f"one-trace strokes ({lw * 1000:g} µm) close {widened_closed} more")
        if gl.narrow:
            n_c = check_layer_count(p, plan.n_layers, L.k) if per_k else plan.n_layers
            bits.append(f"{gl.narrow} narrow below the {c_k * 1000:.0f} µm clearance"
                        + (f" (at {n_c} layers)" if abs(c_k * 1000 - p.clearance_um) > 1e-6 else ""))
        found.append((gl, sev, f"k={L.k}: " + (f"of the {gl.checked} gap(s) of the pattern here, " if gl.checked else "")
                      + "; ".join(bits)))
    flags += _gap_flags(found)
    rep.merged = sum(g.merged for g in rep.layers)
    rep.keep_factor = _area_quantile(needs_all, KEEP_GAP_AREA_SHARE)
    rep.keep_factor_all = max((f for f, _ in needs_all), default=None)
    return rep, flags
