"""
ajslice.slicer.classify — slice polygons → Columns (pillars / struts) + PathFeatures.

Decision rules (full text, thresholds and reasons: docs/classify_rules.md; all [ASSUMED] until the
maintainer tunes them).  Per section, in this order:

  strut  (R1: a thin strut in a 3D design prints as point-wise particle
         drops) — sections are first tracked layer-to-layer; the local drift of the track gives the
         lean, and the section is "un-tilted" (compressed by sin(lean) along the drift) before the
         compactness test, so a tilted strut's 1/sin(lean) elongation does not turn it into a wall.
         Strut iff un-tilted MRR aspect ≤ 2.5 and un-tilted equivalent diameter ≤ profile.pillar_max_diam.
         → one Arc per layer at the section centroid, radius = clamp(D/2, droplet/2, 3·droplet/2) with D the
           column's modelled (tilt-corrected) diameter — (group convention, VERTICAL_DIAM_ARRAY.lsp:
           a pillar of diameter D is ArcR = D/2); a strut no wider than one droplet is a point drop (ArcR = droplet/2).
         For a vertical section this is exactly the v0.1 pillar rule.
         v1.6 (2026-11-10): the drop must land on the section (its centroid is
           material) and cover ≥ STRUT_DROP_COVER_MIN of it (of its true section if leaning,
           2026-11-10); ArcR = d/2 + (D − line)/2 so the drop prints D (`strut_arc_radius_mm`; D ≤ one line → d/2, one line
           wide); one Arc up to the widest width it prints to size (`one_arc_max_width_mm`: stroke + 2 droplets, ArcR
           3d/2; a post that is solid in the original STL stays a solid filled pillar) — a wider compact section up to the pillar limit prints traced (outline + fill);
           `stack.meta["no_strut"]` regions are never struts.
         v1.6 (fix 1): a strut section whose drop SUPPORT checks (a column's first drop, a drop that moved or
           grew past one step) and whose printed disc reaches more than one allowed step past what prints on the layer
           below while the section itself does not — a non-round bit, a one-layer column on a body's edge — prints
           traced inside its outline (wall / fill) instead (`_drops_jutting`); a section whose design juts keeps its drop.
         A tracked section whose own drop would be wider than the drop below by more than dz/tan θc starts
         a new column (widening break, fix round 2026-10-23).
  wall   : min width ≤ 2 droplets (erosion by one droplet is empty) → Voronoi medial-axis centreline(s); a ring
           (one cycle) → ONE closed ring rebuilt from the slice's own vertices (`_mid_ring`, fix round A1)
  leaning ring (fix round A3): a one-hole section wider than 2 droplets as sliced whose true width (slice width
           × sin θ, θ = lean of its down-facing contour) is ≤ 2 droplets → ONE closed ring offset into the wall
           from that contour (`_tilt_ring`)
  thick  : 2 < width ≤ 4 droplets and elongated (area / width² ≥ 3) → contour-parallel rings chained
           into one polyline (fill.concentric_fill); the outer bead edge sits on the contour (v1.6 D3: the first ring
           half a LINE in; under one line: a centre trace)
  fill   : everything else → closed OUTLINE (+ hole outlines) + spiral / raster FILL (v1.6 D2: edge "auto" puts every
           outline bead inside the outline; "contour" is *Full coverage*, the user's choice)

Compact sections that were NOT made struts only because they exceed pillar_max_diam (≤ 2 × the
threshold) are counted (`counts["compact_over_pillar_max"]`) so the pipeline can tell the user to
raise --pillar-max.

v1.1 (PLAN_v1.1 §4): a strut section printed as one drop whose drop covers less than
STRUT_DROP_COVER_MIN of the section's area — the drop's printed disc (centroid, stroke / 2 + ArcR − droplet / 2, as
`slicer.widen`'s footprint) ∩ the section / the section — is a WARN `STRUT_DROP` on that layer: "If the question is
making a single drop strut, yes, thats fine, but maybe make it a warn layer that print speed will have to slow down
significantly at these layers".  The drop, the column and every rule above are unchanged; only the flag is added
(`_strut_drop_flags`).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Iterator, Optional

import networkx as nx
import numpy as np
import shapely
import shapely.ops
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import voronoi_diagram

from ..model import (Column, Flag, PathFeature, ProcessProfile, Severity, SliceLayer, arc_radius_for_printed,
                     deposit_mm, printed_arc_radius_for, printed_arc_radius_mm)
from ..progress import poll
from ..rules.constraints import lean_angle_deg
from . import reuse
from .fill import concentric_fill, mrr_angle_deg, raster_fill, spiral_fill
from .slice import is_thinner_than, polygon_mrr_dims

log = logging.getLogger(__name__)

PILLAR_MAX_ASPECT = 2.5              # un-tilted MRR long/short of a strut section (v0.1 value)
STRUT_MIN_LEAN_DEG = 15.0            # [ASSUMED] tilt correction considered down to this lean
STRUT_LEAN_WINDOW = 3                # layers each side for the local drift (lean) estimate
NEAR_MISS_FACTOR = 2.0               # compact_over_pillar_max counts d ≤ 2 × pillar_max
STRUT_WIDER_TOL = 1.02               # STRUT_WIDTH INFO when modelled and printed width differ by > 2 %
ARC_R_CAP_DROPLETS = 1.5             # ArcR cap = 3 × droplet/2 (checkpoint 1)
WALL_MAX_WIDTH_DROPLETS = 2.0
THICK_WALL_MAX_WIDTH_DROPLETS = 4.0  # [ASSUMED]
THICK_WALL_MIN_ELONGATION = 3.0      # [ASSUMED] area / (max inscribed width)²
#: v1.1: a strut section its one drop covers less of than this share (drop disc ∩ section / section)
#: is a WARN STRUT_DROP — slow the print speed well down at that layer [ASSUMED]
STRUT_DROP_COVER_MIN = 0.75
STRUT_DROP_CODE = "STRUT_DROP"
STRUT_DROP_QUAD_SEGS = 64            # the drop disc as a 256-gon: its area is 0.01 % under the circle's (ours)
#: v1.6 (rules card 2026-11-10): a wall narrower than one line prints one line wide, centred, and says so (one INFO)
NARROW_CODE = "ONE_LINE"
Pt = tuple[float, float]


def strut_arc_radius_mm(profile: ProcessProfile, width_mm: float) -> float:
    """v1.6 D1: the Arc radius that prints a strut of designed width W at W — printed width = stroke + 2·(ArcR − d/2)
    (`model.arc_radius_for_printed`), so ArcR = d/2 + (W − stroke)/2 (the stroke is one line by default) — kept in the
    clamp [d/2, 3d/2].  W at or under one line keeps ArcR = d/2: one column one line wide, as the parametric pillar
    files (`generators`, `lattice` keep their own radii)."""
    d = profile.droplet_mm
    return min(max(arc_radius_for_printed(profile, 0.5 * float(width_mm)), 0.5 * d), ARC_R_CAP_DROPLETS * d)


def one_arc_max_width_mm(profile: ProcessProfile) -> float:
    """v1.6 D1 (a post that is solid in the original STL stays a solid filled pillar): the widest designed width ONE Arc prints to size inside the clamp [d/2, 3d/2] — the drop model's
    width at ArcR = 3d/2, stroke + 2 droplets (115 µm at preset 300, 116.3 µm at 300-LFP / 300-NMC; ours).  A single
    Arc that wide prints a solid post (no open-core rule for struts; the pins keep theirs, `optimize.pins`)."""
    return 2.0 * printed_arc_radius_for(profile, ARC_R_CAP_DROPLETS * profile.droplet_mm)


def strut_max_width_mm(profile: ProcessProfile) -> float:
    """v1.6 D1: the classifier's strut limit — the pillar limit (`pillar_max_diam_um`, 4 droplets by default) or the
    widest width one Arc prints to size (`one_arc_max_width_mm`), whichever is less.  A compact section between this and
    the pillar limit (115–120 µm at preset 300) prints traced, outline + fill with the bead inside, solid (2026-11-10:
    "make the classifier's pillar limit the widest width one Arc prints to size, or print sections between the two
    traced" — both)."""
    return min(float(profile.pillar_max_diam_mm), one_arc_max_width_mm(profile))


@dataclass
class ClassifyResult:
    columns: list[Column]
    paths: list[PathFeature]
    flags: list[Flag]
    counts: dict[str, int] = field(default_factory=dict)
    strut_width_mm: dict[str, float] = field(default_factory=dict)   # column id → modelled width
    near_miss: list[tuple[int, float]] = field(default_factory=list)  # (k, un-tilted diameter mm)

    def __iter__(self) -> Iterator:          # allows: columns, paths, flags = classify(...)
        yield self.columns
        yield self.paths
        yield self.flags


@dataclass
class _Shape:
    poly: Polygon
    kind: str
    cx: float
    cy: float
    r_eq: float
    short: float
    long: float
    aspect: float = math.inf
    d_true: float = 0.0          # un-tilted equivalent diameter (mm)
    aspect_true: float = math.inf
    lean_deg: float = 90.0       # local lean of the strut track (90 = vertical / untracked)
    near_miss: bool = False
    tilt: Optional["_TiltRing"] = None   # leaning thin annular wall → one closed ring (fix round A3)
    edge: str = "contour"        # v0.8: where a fill section's outline bead sits ("inset" | "contour"; EDGE_MODES)
    body_edge: str = "contour"   # v1.5 E1: its body's placement (`_body_edges`), taken by `edge` for fill / thick
    keep: Optional[object] = None    # v1.5 E1: the kept-open space next to this section (stack.meta["keep_open"]) or None
    traced: bool = False             # v1.5 (P3): stack.meta["traced"] — never a strut, prints outline + fill
    core_traced: bool = False        # v1.6 D1: compact, but wider than one Arc prints to size → printed traced
    no_strut: bool = False           # v1.6: stack.meta["no_strut"] — never a strut, prints as a wall / fill
    drop_jut: bool = False           # v1.6: its drop's disc would jut past the layer below, the section does
                                     # not → printed traced (`_drops_jutting`)


def _measure(poly: Polygon) -> _Shape:
    r_eq = math.sqrt(max(poly.area, 0.0) / math.pi)
    short, long_ = polygon_mrr_dims(poly)
    aspect = (long_ / short) if short > 0 else math.inf
    c = poly.centroid
    return _Shape(poly, "", float(c.x), float(c.y), r_eq, short, long_, aspect,
                  d_true=2.0 * r_eq, aspect_true=aspect)


def _untilt(s: _Shape, vx: float, vy: float) -> tuple[float, float, float]:
    """(lean_deg, un-tilted aspect, un-tilted equivalent diameter) for drift (vx, vy) mm per mm of z.

    A strut leaning at θ from the substrate has horizontal sections stretched by 1/sin θ along the
    drift; compressing the section by sin θ along the drift recovers its true cross-section."""
    vn = math.hypot(vx, vy)
    if vn < 1e-9:
        return 90.0, s.aspect, 2.0 * s.r_eq
    sin_t = 1.0 / math.sqrt(1.0 + vn * vn)
    lean = math.degrees(math.atan2(1.0, vn))
    ang = math.degrees(math.atan2(vy, vx))
    g = affinity.rotate(s.poly, -ang, origin=(s.cx, s.cy))
    g = affinity.scale(g, xfact=sin_t, yfact=1.0, origin=(s.cx, s.cy))
    short, long_ = polygon_mrr_dims(g)
    aspect = (long_ / short) if short > 0 else math.inf
    return lean, aspect, 2.0 * math.sqrt(max(s.poly.area, 0.0) * sin_t / math.pi)


@dataclass
class _TrueSection:
    """v1.6: a leaning section's TRUE section and the drop's place (its centroid), for `_drop_cover_ok`."""
    poly: Polygon
    cx: float
    cy: float


def _true_section(s: _Shape, vx: float, vy: float) -> _TrueSection:
    """v1.6 (the true section is checked): the section cut square to a leaning strut's axis — the
    sliced section compressed by sin(lean) along the drift (vx, vy) about its centroid, as `_untilt` does for the aspect
    (a turned copy: a cover does not depend on the turn; the centroid stays where the drop goes)."""
    vn = math.hypot(vx, vy)
    if vn < 1e-9:
        return _TrueSection(s.poly, s.cx, s.cy)
    sin_t = 1.0 / math.sqrt(1.0 + vn * vn)
    g = affinity.rotate(s.poly, -math.degrees(math.atan2(vy, vx)), origin=(s.cx, s.cy))
    return _TrueSection(affinity.scale(g, xfact=sin_t, yfact=1.0, origin=(s.cx, s.cy)), s.cx, s.cy)


# --------------------------------------------------------------------------- #
# tracking (shared by the candidate pass and the strut pass)
# --------------------------------------------------------------------------- #
def _track(per_layer: list[tuple[int, list[tuple[int, float, float]]]], max_jump: float
           ) -> list[list[tuple[int, int, float, float]]]:
    """Greedy global nearest-centroid tracking (v0.1 semantics, KD-tree candidates).

    per_layer: [(k, [(item, x, y), …]), …] in increasing k.  A match needs distance ≤ max_jump × gap
    (gap = layers since the track was last seen); a track survives ONE empty layer.  New tracks start
    in (y, x) order.  Returns tracks as [(k, item, x, y), …]."""
    tracks: list[list[tuple[int, int, float, float]]] = []
    active: list[int] = []                      # indices into tracks
    for k, items in per_layer:
        items = sorted(items, key=lambda t: (round(t[2], 6), round(t[1], 6)))
        cands: list[tuple[float, int, int]] = []
        if active and items:
            xy = np.array([(x, y) for _, x, y in items])
            tree = cKDTree(xy)
            for ai, ti in enumerate(active):
                kl, _, tx, ty = tracks[ti][-1]
                gap = k - kl
                for pi in tree.query_ball_point((tx, ty), r=max_jump * gap):
                    dist = math.hypot(items[pi][1] - tx, items[pi][2] - ty)
                    if dist <= max_jump * gap:
                        cands.append((dist, ai, pi))
        cands.sort()
        used_t: set[int] = set()
        used_p: set[int] = set()
        for _, ai, pi in cands:
            if ai in used_t or pi in used_p:
                continue
            used_t.add(ai)
            used_p.add(pi)
            it, x, y = items[pi]
            tracks[active[ai]].append((k, it, x, y))
        for pi, (it, x, y) in enumerate(items):
            if pi not in used_p:
                tracks.append([(k, it, x, y)])
                active.append(len(tracks) - 1)
        active = [ti for ti in active if k - tracks[ti][-1][0] <= 1]
    return tracks


def _local_drift(track: list[tuple[int, int, float, float]], i: int, z_of_k: dict[int, float],
                 lh: float) -> tuple[float, float]:
    lo, hi = max(0, i - STRUT_LEAN_WINDOW), min(len(track) - 1, i + STRUT_LEAN_WINDOW)
    if hi == lo:
        return 0.0, 0.0
    (k0, _, x0, y0), (k1, _, x1, y1) = track[lo], track[hi]
    dz = (z_of_k[k1] - z_of_k[k0]) if (k0 in z_of_k and k1 in z_of_k) else (k1 - k0) * lh
    if dz <= 0:
        return 0.0, 0.0
    return (x1 - x0) / dz, (y1 - y0) / dz


#: shares of the classify stage for the progress bar: contour measures, strut un-tilting, then the per-layer pass
PREP_SPAN = ((0.0, 0.12), (0.12, 0.2), (0.2, 1.0))


def _is_traced(s: _Shape, k: int, traced: Optional[list]) -> bool:
    """v1.5 (P3): `stack.meta["traced"]` = [{"k0", "k1" (inclusive), "xy" (mm), "r" (mm)}, …] — a section whose
    centroid lies within r of xy on a layer k0 ≤ k ≤ k1 is printed traced (outline + fill), never as a strut drop."""
    for t in traced or ():
        try:
            k0, k1, (x, y), r = int(t["k0"]), int(t["k1"]), t["xy"], float(t["r"])
        except (KeyError, TypeError, ValueError):
            continue
        if k0 <= k <= k1 and math.hypot(s.cx - float(x), s.cy - float(y)) <= r:
            return True
    return False


def _drop_lands_on_section(s: _Shape) -> bool:
    """A strut is ONE drop at the section's centroid: it is only a strut when that point is material.  A thin ring, a
    tube wall or a C-shape has a small area (so a small equivalent diameter) but its centroid lies in its hole: one
    drop there prints nothing of it (review 2026-11-10, T08).  Such a section is a wall / fill like any other."""
    return bool(shapely.intersects_xy(s.poly, s.cx, s.cy))


def _no_strut_at(no_strut, k: int):
    """v1.6 (the hook): the region of layer k (a geometry, or None) where `stack.meta["no_strut"]` says nothing is a
    strut — a list indexed by k or {k: …}, each entry a polygon or a list of polygons (mm); None / empty → none."""
    try:
        g = no_strut.get(k) if isinstance(no_strut, dict) else (no_strut[k] if 0 <= k < len(no_strut) else None)
    except (TypeError, IndexError, KeyError, AttributeError):
        return None
    if g is None:
        return None
    if not hasattr(g, "geom_type"):
        parts = [p for p in g if p is not None and hasattr(p, "geom_type") and not p.is_empty]
        if not parts:
            return None
        g = shapely.union_all(parts)
    if g.is_empty:
        return None
    shapely.prepare(g)
    return g


def _drop_cover_ok(rows: list, profile: ProcessProfile) -> list:
    """v1.6: per (section, width) in `rows`, whether its one drop — at the centroid, ArcR for that width (D1),
    the printed disc of the drop model — covers at least STRUT_DROP_COVER_MIN of it (`strut_drop_cover`, vectorised)."""
    if not rows:
        return []
    polys = np.array([s.poly for s, _ in rows], dtype=object)
    cx = np.array([s.cx for s, _ in rows])
    cy = np.array([s.cy for s, _ in rows])
    rr = np.array([printed_arc_radius_for(profile, strut_arc_radius_mm(profile, w)) for _, w in rows])
    xy, owner = shapely.get_coordinates(polys, return_index=True)
    far = np.zeros(len(rows))
    np.maximum.at(far, owner, np.hypot(xy[:, 0] - cx[owner], xy[:, 1] - cy[owner]))
    ok = np.ones(len(rows), dtype=bool)
    part = np.nonzero(far > rr)[0]
    if len(part):
        discs = shapely.buffer(shapely.points(cx[part], cy[part]), rr[part], quad_segs=STRUT_DROP_QUAD_SEGS)
        a = shapely.area(polys[part])
        cover = np.where(a > 0, shapely.area(shapely.intersection(polys[part], discs)) / np.where(a > 0, a, 1.0), 1.0)
        ok[part] = cover >= STRUT_DROP_COVER_MIN
    return ok.tolist()


def _classify_struts(per_layer: list[tuple[int, list[_Shape]]], profile: ProcessProfile,
                     z_of_k: dict[int, float], tilt_correction: bool, on_prep=None,
                     traced: Optional[list] = None, no_strut=None) -> dict:
    """Mark strut sections (kind = "pillar") and near misses in place (R1).  v1.5: sections `_is_traced` are left out
    (marked ``traced``): they print as outline + fill like any compact section over the pillar maximum.

    v1.6: a compact section is a strut only when (1) its one drop lands on it — the
    centroid is material (a tube's centroid lies in its hole); (2) one Arc prints it to size — its width is
    at most `strut_max_width_mm`; a wider one up to the pillar limit is ``core_traced``: it
    prints traced, outline + fill with the bead inside, solid; (3) that drop's printed disc covers at
    least STRUT_DROP_COVER_MIN of it — of its TRUE section when the tilt correction took it as leaning (v1.6,
    2026-11-10; the STRUT_DROP WARN still says how much of the sliced section its drop
    covers).  Otherwise it is a wall / fill.
    Sections in `no_strut` (`stack.meta["no_strut"]`, `_no_strut_at`: centroid inside) are never struts.  Near misses
    are only the sections a higher `--pillar-max` would make struts.  Returns counts for the notes."""
    d, pmax, lh = profile.droplet_mm, profile.pillar_max_diam_mm, profile.layer_height_mm
    smax = strut_max_width_mm(profile)
    near_max = min(NEAR_MISS_FACTOR * pmax, one_arc_max_width_mm(profile))
    s_min = math.sin(math.radians(STRUT_MIN_LEAN_DEG)) if tilt_correction else 1.0
    lookup: dict[tuple[int, int], _Shape] = {}
    cand_layers = []
    for k, shapes in per_layer:
        poll()                                               # a stop point per layer (the user's stop only)
        items = []
        ns = _no_strut_at(no_strut, k) if no_strut is not None else None
        for i, s in enumerate(shapes):
            lookup[(k, i)] = s
            if traced and _is_traced(s, k, traced):
                s.traced = True
                continue
            if ns is not None and shapely.intersects_xy(ns, s.cx, s.cy):
                s.no_strut = True
                continue
            if (s.aspect * s_min <= PILLAR_MAX_ASPECT
                    and 2.0 * math.sqrt(s.poly.area * s_min / math.pi) <= NEAR_MISS_FACTOR * pmax):
                items.append((i, s.cx, s.cy))
        cand_layers.append((k, items))
    tracks = _track(cand_layers, d)
    counts = {"strut_off_material": 0, "strut_traced": 0, "strut_low_cover": 0,
              "no_strut": sum(s.no_strut for s in lookup.values())}
    need_cover: list = []                                    # (section, width) whose drop cover decides
    need_true: list = []                                     # v1.6: (leaning section, its true section)
    for t_i, tr in enumerate(tracks):
        if on_prep is not None:
            on_prep("un-tilting strut track", t_i + 1, len(tracks), tr[0][0], PREP_SPAN[1])
        for j, (k, i, _, _) in enumerate(tr):
            s = lookup[(k, i)]
            leaning = False
            if tilt_correction and len(tr) > 1:
                vx, vy = _local_drift(tr, j, z_of_k, lh)
                lean, a_u, d_u = _untilt(s, vx, vy)
                s.lean_deg = lean
                # the MORE COMPACT of {as sliced, un-tilted} decides: a rotated bar (sliced section
                # stretched along the drift) is judged un-tilted; an oblique stack of round sections
                # (the AJ300's own angled pillar) is judged as sliced.  Never stricter than v0.1.
                if a_u < s.aspect:
                    s.aspect_true, s.d_true = a_u, d_u
                    leaning = True
            if s.aspect_true <= PILLAR_MAX_ASPECT:
                if s.d_true <= pmax:
                    if not _drop_lands_on_section(s):                  # a wall / fill
                        counts["strut_off_material"] += 1
                    elif (min(s.d_true, s.short) if leaning else s.d_true) > smax * (1.0 + 1e-9):
                        # D1: wider than one Arc prints to size.  A leaning strut is judged by its narrow side as
                        # sliced (its true width, lean-free): near a track's ends the lean estimate is biased and
                        # the un-tilted area width overshoots (a Ø 60 µm strut at 30° read 62–70 µm; ours)
                        s.core_traced = True
                        counts["strut_traced"] += 1
                    elif leaning:
                        # v1.6 (the true section is checked): a leaning section is a strut only
                        # when its one drop covers ≥ STRUT_DROP_COVER_MIN of its TRUE section (cut square to the axis),
                        # as an upright one; the lean's stretch alone no longer exempts it (a '+' at 75°).  The
                        # STRUT_DROP WARN still measures the sliced section (a round strut leaning under ~48.6°)
                        need_true.append((s, _true_section(s, vx, vy)))
                    else:
                        need_cover.append((s, s.d_true))
                elif s.d_true <= near_max:
                    s.near_miss = True
    for (s, _), ok in zip(need_cover, _drop_cover_ok(need_cover, profile)):
        if ok:
            s.kind = "pillar"
        else:
            counts["strut_low_cover"] += 1
    for (s, _), ok in zip(need_true, _drop_cover_ok([(t, s.d_true) for s, t in need_true], profile)):   # v1.6
        if ok:
            s.kind = "pillar"
        else:
            counts["strut_low_cover"] += 1
    return counts


def layer_width_mm(s: _Shape) -> float:
    """v1.6: the width a strut section prints to (D1) on its own layer — its un-tilted equivalent diameter,
    and for a section the tilt correction un-tilted (a leaning strut) its narrow side as sliced, min(un-tilted Ø, MRR
    short side), as `_classify_struts` judges one (the lean estimate is biased near a track's ends)."""
    if s.d_true < 2.0 * s.r_eq - 1e-12:                    # un-tilted: a leaning strut
        return min(s.d_true, s.short)
    return s.d_true


def _layer_radii(profile: ProcessProfile, shapes: list, ks: list, r: float, step: float) -> dict:
    """v1.6: a column's drop size per layer.  Each layer's ArcR is D1's
    for its own section (`strut_arc_radius_mm` of `layer_width_mm`, inside D1's clamp).  Only when the column's one ArcR
    `r` would print some layer's edge more than one allowed step `step` (layer height / tan critical) off that layer's
    own size (printed radii compared: stroke / 2 + ArcR − droplet / 2 differs by the ArcR difference; a section under
    one line prints one line either way) does the column get them: {k: ArcR} for the layers that differ from `r`.
    Otherwise {} — one ArcR, the column as before."""
    rk = [strut_arc_radius_mm(profile, layer_width_mm(s)) for s in shapes]
    if not rk or max(abs(x - r) for x in rk) <= step * (1.0 + 1e-9) + 1e-12:
        return {}
    return {int(k): float(x) for k, x in zip(ks, rk) if abs(x - r) > 1e-12}


def _build_columns(per_layer: list[tuple[int, list[_Shape]]], profile: ProcessProfile,
                   z_of_k: dict[int, float]) -> tuple[list[Column], dict[str, float]]:
    """Second pass: track the accepted strut sections into Columns (ids P000… by first appearance)."""
    d, lh = profile.droplet_mm, profile.layer_height_mm
    layers = [(k, [(i, s.cx, s.cy) for i, s in enumerate(shapes) if s.kind == "pillar"])
              for k, shapes in per_layer]
    by_k = dict(per_layer)

    def dz(k0: int, k1: int) -> float:
        if k0 in z_of_k and k1 in z_of_k:
            return z_of_k[k1] - z_of_k[k0]
        return (k1 - k0) * lh

    # the lean as the checks judge it: over the layer spacing, or with a fitted growth range over the pillars' low end
    f_lean = profile.lean_growth_factor("pillar")
    dz_lean = dz if f_lean == 1.0 else (lambda k0, k1: dz(k0, k1) * f_lean)
    crit = profile.critical_angle_deg
    tanc = math.tan(math.radians(crit)) if 0.0 < crit < 90.0 else math.inf

    def arc_r_of(s: _Shape) -> float:
        return strut_arc_radius_mm(profile, s.d_true)                   # v1.6 D1 (was clamp(D/2))

    pieces: list[tuple[int, int, list]] = []                 # (k_start, track index, sections)
    for t_i, tr in enumerate(_track(layers, d)):
        cur = [tr[0]]
        for prev, nxt in zip(tr, tr[1:]):
            # fix round (bowl tip, blind 3b): a section whose own drop (ArcR = clamp(D/2)) would be wider than
            # the drop below by more than the step limit dz/tan θc is not the same strut — the wider part starts
            # a new column (own ArcR) and SUPPORT checks its first drop against the drop below (radius-aware).
            # In ArcR terms, so a section that only fills in (area up, outline not) or is clamped anyway does
            # not break.  [ASSUMED]
            grow = arc_r_of(by_k[nxt[0]][nxt[1]]) - arc_r_of(by_k[prev[0]][prev[1]])
            if grow > dz(prev[0], nxt[0]) / tanc * (1.0 + 1e-9) + 1e-12:
                pieces.append((cur[0][0], t_i, cur))
                cur = []
            cur.append(nxt)
        pieces.append((cur[0][0], t_i, cur))
    pieces.sort(key=lambda t: (t[0], t[1]))                 # ids by first appearance, as before
    cols: list[Column] = []
    widths: dict[str, float] = {}
    step = profile.layer_height_mm / tanc if tanc > 0 else 0.0     # the allowed step (from the profile)
    for n, (_, _, tr) in enumerate(pieces):
        cid = f"P{n:03d}"
        centers = [(k, x, y) for k, _, x, y in tr]
        w_model = float(np.median([by_k[k][i].d_true for k, i, _, _ in tr]))
        r = strut_arc_radius_mm(profile, w_model)       # v1.6 D1: prints w_model (one line when narrower)
        col = Column(id=cid, centers=centers, radius_mm=r, base_xy=(centers[0][1], centers[0][2]),
                     layer_name=f"PILLAR_{cid}", radii=_layer_radii(profile, [by_k[k][i] for k, i, _, _ in tr],
                                                                    [k for k, _, _, _ in tr], r, step))
        col.lean_deg = [lean_angle_deg(x1 - x0, y1 - y0, dz_lean(k0, k1))
                        for (k0, x0, y0), (k1, x1, y1) in zip(centers, centers[1:])]
        col.min_lean_deg = min(col.lean_deg) if col.lean_deg else 90.0
        widths[cid] = w_model
        cols.append(col)
    return cols, widths


# --------------------------------------------------------------------------- #
# v1.6 (fix 1): a drop that juts past what prints below, on a section that does not, prints traced
# --------------------------------------------------------------------------- #
#: rounds of `_drops_jutting` (each round only takes sections out of columns, and every column that lost one is rebuilt
#: and checked again) — an iteration cap, not a physical value (ours)
DROP_JUT_ROUNDS = 8
DROP_JUT_DISC_POINTS = 256           # the printed disc's outline sampled at 256 points (its jut to 0.01 % of r; ours)


def _print_region(k: int, shapes: list, discs: list):
    """What layer k prints, as `slicer.support` counts it: the layer's sections ∪ the printed discs of its drops
    (`discs` = [(x, y, printed radius)]).  None when the layer has nothing."""
    g = [s.poly for s in shapes] + [shapely.Point(x, y).buffer(r, quad_segs=STRUT_DROP_QUAD_SEGS) for x, y, r in discs]
    if not g:
        return None
    u = shapely.union_all(g)
    if u.is_empty:
        return None
    shapely.prepare(u)
    return u


def _reach_past(pts: np.ndarray, B) -> float:
    """The farthest any of `pts` (an (n, 2) array, mm) lies from region B (0 inside it)."""
    if not len(pts):
        return 0.0
    return float(np.max(shapely.distance(shapely.points(pts), B)))


def _juts_past(geom, B, lim: float, d: float) -> bool:
    """True when `geom` reaches more than the allowed step `lim` past B along a part that `slicer.support` would not
    call noise (its overhanging edge under droplet / 2 AND its area under (droplet / 2)² — the same rule, ours)."""
    from .support import NOISE_AREA_DROPLETS2, NOISE_EDGE_DROPLETS
    tol = lim * (1.0 + 1e-6) + 1e-12
    pts = shapely.get_coordinates(shapely.segmentize(geom.boundary, max(lim / 8.0, 1e-6)))
    if _reach_past(pts, B) <= tol:
        return False
    out = geom.difference(B.buffer(tol, quad_segs=STRUT_DROP_QUAD_SEGS))
    for q in shapely.get_parts(out):
        if q.is_empty or q.area <= 0.0:
            continue
        edge = float(geom.boundary.intersection(q.buffer(1e-9, quad_segs=4)).length)
        if edge >= NOISE_EDGE_DROPLETS * d or q.area >= NOISE_AREA_DROPLETS2 * d * d:
            return True
    return False


def _drops_jutting(per_layer: list[tuple[int, list[_Shape]]], columns: list[Column], profile: ProcessProfile,
                   z_of_k: dict[int, float]) -> list[_Shape]:
    """v1.6 (fix 1; the rule "an optimized design never FAILs in the program's own slice"): the strut sections
    whose one drop prints a disc (M1: stroke / 2 + ArcR − droplet / 2) reaching more than one allowed step (layer
    height / tan critical) past what prints on the layer below (`_print_region`, as `slicer.support` counts it) while
    the section itself does not — a non-round bit, a short one-layer column on the edge of a body: the round print of a
    bit the design keeps within the step.  Such a section prints traced inside its outline (wall / fill / one line,
    D1–D3) instead of one drop.  A section whose design juts (a nail's head, a pillar head, a strut starting in mid-air)
    keeps its drop and SUPPORT judges it as before.  Only a drop SUPPORT checks is looked at: a column's first drop,
    or a drop that moved or grew by more than one step (a drop repeating the drop below, or whose step is ANGLE's —
    fix 3 — is never SUPPORT's).  Layer 0 and the stack's first layer stand on the substrate."""
    from ..rules.constraints import step_below_critical
    d, stroke = profile.droplet_mm, profile.arc_stroke_mm
    crit = profile.critical_angle_deg
    tanc = math.tan(math.radians(crit)) if 0.0 < crit < 90.0 else math.inf
    f_sup, f_ang = profile.lean_growth_factor(None), profile.lean_growth_factor("pillar")
    by_k = dict(per_layer)
    k_first = min(by_k) if by_k else 0
    shape_at = {(k, s.cx, s.cy): s for k, shapes in per_layer for s in shapes if s.kind == "pillar"}
    discs: dict[int, dict] = {}
    for c in columns:
        for (k, x, y) in c.centers:
            discs.setdefault(k, {})[(x, y)] = printed_arc_radius_mm(c.radius_at(k), d, stroke)
    regions: dict[int, object] = {}

    def region(k: int):
        if k not in regions:
            regions[k] = _print_region(k, by_k.get(k, []), [(x, y, r) for (x, y), r in discs.get(k, {}).items()])
        return regions[k]

    ang = np.linspace(0.0, 2.0 * math.pi, DROP_JUT_DISC_POINTS, endpoint=False)
    out: list[_Shape] = []
    for c in columns:
        prev = None
        for (k, x, y) in c.centers:
            poll()                                           # a stop point per drop (the user's stop only)
            r = c.radius_at(k)
            cur = (k, x, y, r)
            if k <= 0 or k == k_first or (k - 1) not in by_k:
                prev = cur
                continue
            dz = (z_of_k[k] - z_of_k[k - 1]) if (k in z_of_k and (k - 1) in z_of_k) else profile.layer_height_mm
            # the step SUPPORT allows (at its growth: the layer spacing, or the lowest low end of a fitted growth
            # range) and ANGLE's own test (at the pillars' low end): the same growths as the checks this mirrors
            lim = (dz if f_sup == 1.0 else dz * f_sup) / tanc if dz > 0 else 0.0
            if prev is not None and prev[0] == k - 1:
                move = math.hypot(x - prev[1], y - prev[2])
                if move + max(0.0, r - prev[3]) <= lim * (1.0 + 1e-9) + 1e-12:
                    prev = cur
                    continue                   # within one step of the drop below: its disc cannot jut past it
                if r <= prev[3] and step_below_critical(profile, x - prev[1], y - prev[2],
                                                        dz if f_ang == 1.0 else dz * f_ang):
                    prev = cur
                    continue                   # ANGLE's step (fix 3): not SUPPORT's
            prev = cur
            s = shape_at.get((k, x, y))
            B = region(k - 1)
            if s is None or B is None:
                continue                       # nothing below at all: the design floats too
            pr = printed_arc_radius_mm(r, d, stroke)
            ring = np.column_stack([x + pr * np.cos(ang), y + pr * np.sin(ang)])
            if _reach_past(ring, B) <= lim * (1.0 + 1e-6) + 1e-12:
                continue
            disc = shapely.Point(x, y).buffer(pr, quad_segs=STRUT_DROP_QUAD_SEGS)
            if _juts_past(disc, B, lim, d) and not _juts_past(s.poly, B, lim, d):
                out.append(s)
                # traced: this layer prints its section, not the disc — the column's next drop starts it again and
                # is judged against that (a cascade is followed up the column in one round)
                discs.get(k, {}).pop((x, y), None)
                regions.pop(k, None)
                prev = None
    return out


# --------------------------------------------------------------------------- #
# v1.1: a strut printed as one drop that covers only part of its section → WARN, slow down there
# --------------------------------------------------------------------------- #
def strut_drop_cover(poly: Polygon, x: float, y: float, arc_r_mm: float, droplet_mm: float,
                     stroke_mm: Optional[float] = None) -> float:
    """The share of strut section `poly` its one drop covers: area(disc ∩ section) / area(section), the disc centred on
    the drop (x, y) with the printed radius stroke / 2 + ArcR − droplet / 2 (M1, `slicer.widen`'s drop footprint).  1.0 when every
    vertex of the section lies in the disc (a disc is convex, so the whole section does) or the section has no area."""
    a = float(poly.area)
    if a <= 0.0:
        return 1.0
    r = printed_arc_radius_mm(arc_r_mm, droplet_mm, stroke_mm)        # the one printed size of an Arc (v1.6 M1)
    c = shapely.get_coordinates(poly)
    if len(c) == 0 or float(np.max(np.hypot(c[:, 0] - x, c[:, 1] - y))) <= r:
        return 1.0
    disc = shapely.Point(x, y).buffer(r, quad_segs=STRUT_DROP_QUAD_SEGS)
    return min(1.0, float(poly.intersection(disc).area) / a)


def _cover_pct_text(cv: float) -> str:
    """The covered share in % as the flag says it: rounded half up ("49.0 %" → "49"), one decimal where rounding would
    reach the 75 % limit (a flagged 74.8 % never reads "75")."""
    n = int(math.floor(cv * 100.0 + 0.5))
    if n >= STRUT_DROP_COVER_MIN * 100.0:
        return f"{math.floor(cv * 1000.0) / 10.0:.1f}"
    return str(n)


def _strut_drop_flags(per_layer: list[tuple[int, list[_Shape]]], columns: list[Column],
                      profile: ProcessProfile) -> list[Flag]:
    """One WARN STRUT_DROP per strut section whose one drop (the column's ArcR) covers less than STRUT_DROP_COVER_MIN of
    it (`strut_drop_cover`, vectorised: a section with every vertex inside its drop's disc is skipped without an
    intersection).  Nothing about the drop or the column changes.  Flags in layer order."""
    d = profile.droplet_mm
    shape_at = {(k, s.cx, s.cy): s for k, shapes in per_layer for s in shapes if s.kind == "pillar"}
    rows: list[tuple[int, Column, _Shape, float]] = []
    for c in columns:
        r = printed_arc_radius_mm(c.radius_mm, d, profile.arc_stroke_mm)     # v1.6 M1 (was ArcR + d/2)
        for (k, x, y) in c.centers:
            s = shape_at.get((k, x, y))
            if s is not None and s.poly.area > 0.0:
                # v1.6: the drop the column prints on this layer
                rows.append((k, c, s, printed_arc_radius_mm(c.radius_at(k), d, profile.arc_stroke_mm)
                             if c.radii else r))
    if not rows:
        return []
    polys = np.array([s.poly for _, _, s, _ in rows], dtype=object)
    cx = np.array([s.cx for _, _, s, _ in rows])
    cy = np.array([s.cy for _, _, s, _ in rows])
    rr = np.array([r for _, _, _, r in rows])
    xy, owner = shapely.get_coordinates(polys, return_index=True)
    far = np.zeros(len(rows))
    np.maximum.at(far, owner, np.hypot(xy[:, 0] - cx[owner], xy[:, 1] - cy[owner]))
    part = np.nonzero(far > rr)[0]
    if not len(part):
        return []
    discs = shapely.buffer(shapely.points(cx[part], cy[part]), rr[part], quad_segs=STRUT_DROP_QUAD_SEGS)
    cover = np.minimum(1.0, shapely.area(shapely.intersection(polys[part], discs)) / shapely.area(polys[part]))
    out: list[Flag] = []
    for j, cv in zip(part.tolist(), cover.tolist()):
        if cv >= STRUT_DROP_COVER_MIN:
            continue
        k, c, s, r = rows[j]
        pct = _cover_pct_text(cv)
        out.append(Flag(Severity.WARN, STRUT_DROP_CODE,
                        f"k={k}: strut {c.id} prints as one drop (ArcR {c.radius_at(k) * 1000:.1f} µm, a "
                        f"{2.0 * r * 1000:.0f} µm disc) that covers only {pct} % of its {s.short * 1000:.0f} × "
                        f"{s.long * 1000:.0f} µm section ({s.poly.area * 1e6:,.0f} µm²) — under "
                        f"{STRUT_DROP_COVER_MIN * 100:g} % [ASSUMED]: slow the print speed well down at this layer; "
                        "the print-time estimate does not include the slowdown",
                        k=k, xy_mm=(s.cx, s.cy), feature_id=c.id))
    out.sort(key=lambda f: (f.k, f.feature_id))
    return out


# --------------------------------------------------------------------------- #
# wall centrelines: Voronoi medial axis → pruned graph → greedy path cover
# --------------------------------------------------------------------------- #
def _densify(coords, spacing: float) -> np.ndarray:
    """Points every ≤ `spacing` along a ring (end point excluded), vectorised."""
    c = np.asarray(coords, dtype=float)
    seg = c[1:] - c[:-1]
    n = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / spacing).astype(int))
    owner = np.repeat(np.arange(len(seg)), n)
    offs = np.concatenate([[0], np.cumsum(n)[:-1]])
    frac = (np.arange(int(n.sum())) - offs[owner]) / n[owner]
    return c[owner] + seg[owner] * frac[:, None]


def _boundary_clearance(poly: Polygon):
    """Exact distance-to-boundary function via an STRtree of the boundary segments
    (replaces shapely.distance(boundary, points), which scans every boundary vertex per point)."""
    segs = []
    for ring in [poly.exterior, *poly.interiors]:
        c = np.asarray(ring.coords)
        segs.append(np.stack([c[:-1], c[1:]], axis=1))
    tree = shapely.STRtree(shapely.linestrings(np.concatenate(segs)))

    def clearance(xy: np.ndarray) -> np.ndarray:
        pts = shapely.points(np.asarray(xy, dtype=float))
        (src, _), dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
        out = np.empty(len(pts))
        out[src] = dist
        return out
    return clearance


def wall_centrelines(poly: Polygon, droplet_mm: float, max_points: int = 3000,
                     notes: Optional[list[str]] = None, line_width_mm: Optional[float] = None,
                     errors: Optional[list] = None) -> list[list[Pt]]:
    """Centreline polylines of a thin polygon (may be several when branched); a one-hole section is ONE closed
    ring (v0.4: always — see `_one_ring`), plus open pieces only for real branches that leave the ring's bead.
    `line_width_mm` = the printed width of one trace (`ProcessProfile.line_width_mm`); None →
    the droplet (v0.4 before the line-width field).  `errors` (optional list) receives the exception of a medial-axis
    search that raised (the Voronoi diagram), as a fact for a caller that must say so."""
    paths = _medial_paths(poly, droplet_mm, max_points, notes, errors)
    if len(poly.interiors) == 1:
        paths = _one_ring(poly, paths, droplet_mm, line_width_mm)
    return paths


def _one_ring(poly: Polygon, paths: list[list[Pt]], d: float, lw: Optional[float] = None) -> list[list[Pt]]:
    """A ring-shaped (one-hole) thin section is ONE continuous closed polyline per layer.
    v0.2–v0.3 relied on the pruned Voronoi graph being one cycle; on a wavy ring whose width drops below the
    sampling / clearance thresholds (the Sand dune vase at ×0.006: ~21 µm wide, 13–30 µm) the graph broke into
    21–28 open pieces routed differently on every layer (~78 % bead coverage, measured by).  Now: when the
    medial cover is not already exactly one closed ring, the ring is rebuilt from the polygon (`_mid_ring`, ordered
    along the found ring if any, else along the hole), and only the parts of the open pieces that leave the ring's
    bead (≥ droplet/2 long — a real spoke or tab) are kept (v0.4, ours)."""
    closed = [p for p in paths if len(p) >= 4 and p[0] == p[-1]]
    opens = [p for p in paths if not (len(p) >= 4 and p[0] == p[-1])]
    if len(closed) == 1 and not opens:
        ring = closed[0]
    else:
        ring = _mid_ring(poly, closed[0]) if closed else _guided_ring(poly, d)
    if ring is None:
        return paths
    lw = d if lw is None else lw
    ring = _best_covering_ring(poly, ring, lw)
    if len(closed) == 1 and not opens:
        return [ring]
    bead = LineString(ring).buffer(lw / 2.0, quad_segs=8)
    out = [ring]
    for p in opens + closed[1:]:
        rest = LineString(p).difference(bead)
        for g in shapely.get_parts(rest):
            if g.geom_type == "LineString" and g.length >= d / 2.0:
                out.append([(float(x), float(y)) for x, y in g.coords])
    return out


def _medial_paths(poly: Polygon, droplet_mm: float, max_points: int = 3000,
                  notes: Optional[list[str]] = None, errors: Optional[list] = None) -> list[list[Pt]]:
    """Centreline polylines of a thin polygon from its medial axis (v0.2–v0.3 `wall_centrelines`).

    Medial axis ≈ Voronoi edges of densified boundary samples that lie inside the
    polygon; spurs toward convex corners are pruned by clearance; the remaining
    graph is covered greedily by its longest paths (each → one LWPOLYLINE).
    If the boundary had to be sampled coarser than min(w/3, droplet/2) because of
    `max_points`, a line is appended to `notes`."""
    w_est = 2.0 * poly.area / poly.length if poly.length > 0 else droplet_mm   # ≈ mean thickness
    want = min(w_est / 3.0, droplet_mm / 2.0)
    spacing = max(want, poly.length / max_points)
    if notes is not None and spacing > want * 1.0001:
        notes.append(f"boundary sampled every {spacing*1000:.1f} µm (> {want*1000:.1f} µm wanted; "
                     f"perimeter {poly.length:.2f} mm, max_points={max_points}) — centreline approximate")
    pts = [_densify(_canonical_ring(poly.exterior), spacing)] + \
        [_densify(_canonical_ring(r), spacing) for r in poly.interiors]
    pts = np.concatenate(pts)
    if not _voronoi_ok(pts):                      # fix round A7: degenerate / too small — no Voronoi call
        return []
    from ..workmeter import count
    count("medial_points", len(pts))              # the optimizer's work meter (a no-op outside an optimizer run)
    try:
        vd = voronoi_diagram(MultiPoint(pts), edges=True)
    except Exception as exc:                      # GEOS on a degenerate set: report, never fatal
        log.warning("voronoi failed: %s", exc)
        if notes is not None:
            notes.append(f"medial axis (Voronoi) failed: {exc}")
        if errors is not None:
            errors.append(exc)
        return []
    parts = []
    for g in getattr(vd, "geoms", [vd]):
        parts.extend(g.geoms if g.geom_type == "MultiLineString" else [g])
    if not parts:
        return []
    coords, idx = shapely.get_coordinates(parts, return_index=True)
    same = idx[1:] == idx[:-1]
    S = np.stack([coords[:-1][same], coords[1:][same]], axis=1)       # (n, 2, 2)
    if len(S) == 0:
        return []
    clearance = _boundary_clearance(poly)
    lines = shapely.linestrings(S)
    shapely.prepare(poly)
    inside = shapely.contains(poly, lines)
    # clearance only for edges inside the polygon: identical result, and the STRtree nearest query is
    # slow for the many Voronoi edges that converge on the centre of a ring's hole (ours, profiling)
    ok = np.zeros(len(S), dtype=bool)
    if inside.any():
        ok[inside] = clearance(S[inside].mean(axis=1)) >= 0.3 * w_est
    paths = _medial_cover(S[ok], clearance, poly, droplet_mm, w_est)
    paths.sort(key=lambda p: (-round(LineString(p).length, 12), tuple(p[0]), tuple(p[-1])))
    return paths


def _medial_cover_nx(S: np.ndarray, clearance, poly: Polygon, droplet_mm: float, w_est: float) -> list[list[Pt]]:
    """The medial edges `S` (n, 2, 2) inside the polygon → its centreline paths, unsorted: the graph (nodes = the end
    points rounded to 0.1 nm), its spurs pruned, each component ONE closed ring or covered by its longest paths.

    The networkx code up to v1.1 (kept as the reference `_medial_cover` is tested against; the FlyinProp
    re-cut spent most of its 23-minute export check here, 177 thin walls on 54 layers)."""
    G = nx.Graph()
    for a, b in S:
        na, nb = (round(a[0], 7), round(a[1], 7)), (round(b[0], 7), round(b[1], 7))
        if na != nb:
            G.add_edge(na, nb, weight=float(np.hypot(*(b - a))))
    if G.number_of_edges() == 0:
        return []
    nodes = list(G.nodes)
    clear = dict(zip(nodes, clearance(np.asarray(nodes))))
    _prune_spurs(G, clear, 0.45 * w_est, 1.0 * w_est)
    paths: list[list[Pt]] = []
    for comp in sorted(nx.connected_components(G), key=min):       # v0.4: component order by geometry
        H = G.subgraph(comp).copy()
        cyc = _ring_cycle(H)
        if cyc is not None:                       # ring wall → ONE closed path (first point repeated)
            if LineString(cyc).length >= droplet_mm / 2:
                paths.append(_mid_ring(poly, cyc) or cyc)
            continue
        for path in _path_cover(H, droplet_mm / 2):
            path = _trim_tips(path, clear, w_est)
            # v0.4: a piece the tip trim left shorter than droplet/2 is dropped like the untrimmed short ones
            # (the complete cover now also reaches the small side pieces v0.3 lost; trimmed, some are 1–5 µm stubs)
            if len(path) >= 2 and LineString(path).length >= droplet_mm / 2:
                paths.append(path)
    return paths


def _medial_cover(S: np.ndarray, clearance, poly: Polygon, droplet_mm: float, w_est: float) -> list[list[Pt]]:
    """`_medial_cover_nx` without networkx (v1.1 G): the same graph as plain dicts {node: {neighbour: weight}} in
    networkx's own insertion orders, and the same steps in the same order — the spur pruning, the components and each
    one's copy (`_adj_copy`: networkx's node order rule included), the ring test, the longest-path cover with its
    Dijkstra sweeps (`_adj_dijkstra`: networkx's heap, counter and strict-improvement rule, so a tie between two
    equally long paths goes the same way, and the ring test's two weighted sizes are summed in the same order).  The
    result is identical, point for point (tests/test_v11_g.py)."""
    adj = _medial_graph(S)
    if not adj:
        return []
    nodes = list(adj)
    clear = dict(zip(nodes, clearance(np.asarray(nodes))))
    _adj_prune_spurs(adj, clear, 0.45 * w_est, 1.0 * w_est)
    paths: list[list[Pt]] = []
    for comp in sorted(_adj_components(adj), key=min):            # v0.4: component order by geometry
        H = _adj_copy(adj, comp)
        cyc = _adj_ring_cycle(H)
        if cyc is not None:
            cyc = _np_points(cyc)
            if LineString(cyc).length >= droplet_mm / 2:
                paths.append(_mid_ring(poly, cyc) or cyc)
            continue
        for path in _adj_path_cover(H, droplet_mm / 2):
            path = _trim_tips(path, clear, w_est)
            if len(path) >= 2 and LineString(path).length >= droplet_mm / 2:
                paths.append(_np_points(path))
    return paths


def _np_points(path: list) -> list:
    """The points of a node path as `_medial_cover_nx` gives them (tuples of numpy floats)."""
    f = np.float64
    return [(f(x), f(y)) for x, y in path]


def _medial_graph(S: np.ndarray) -> dict:
    """{node: {neighbour: weight}} of the medial edges `S`, as `_medial_cover_nx` builds its nx.Graph: the end points
    rounded to 0.1 nm (numpy's rounding, vectorised: the same values as `round` of a numpy float), an edge whose ends
    round together left out, a repeated edge keeping its place and its last weight, nodes in first-seen order."""
    if not len(S):
        return {}
    R = np.round(S, 7)
    D = S[:, 1] - S[:, 0]
    W = np.hypot(D[:, 0], D[:, 1]).tolist()
    keep = ((R[:, 0, 0] != R[:, 1, 0]) | (R[:, 0, 1] != R[:, 1, 1])).tolist()
    adj: dict = {}
    for a, b, w, k in zip(map(tuple, R[:, 0].tolist()), map(tuple, R[:, 1].tolist()), W, keep):
        if not k:
            continue
        da = adj.get(a)
        if da is None:
            da = adj[a] = {}
        db = adj.get(b)
        if db is None:
            db = adj[b] = {}
        da[b] = w
        db[a] = w
    return adj


def _adj_prune_spurs(adj: dict, clear: dict, min_clear: float, max_len: float) -> None:
    """`_prune_spurs` on a plain adjacency dict (same passes, same order)."""
    pruned: dict = {}
    changed = True
    while changed and any(adj.values()):
        changed = False
        for n in [n for n, nb in adj.items() if len(nb) == 1]:
            nbrs = adj.get(n)
            if nbrs is None or len(nbrs) != 1 or clear[n] >= min_clear:
                continue
            nb, w = next(iter(nbrs.items()))
            acc = pruned.get(n, 0.0) + w
            if acc > max_len:
                continue
            pruned[nb] = max(pruned.get(nb, 0.0), acc)
            del adj[nb][n]
            del adj[n]
            changed = True


def _adj_bfs(adj: dict, n: int, source) -> set:
    """networkx's `_plain_bfs` (the set it returns, built in the same order)."""
    seen = {source}
    nextlevel = [source]
    while nextlevel:
        thislevel = nextlevel
        nextlevel = []
        for v in thislevel:
            for w in adj[v]:
                if w not in seen:
                    seen.add(w)
                    nextlevel.append(w)
            if len(seen) == n:
                return seen
    return seen


def _adj_components(adj: dict, nodes=None) -> Iterator[set]:
    """networkx's `connected_components` (of the nodes `nodes` only, every neighbour of which is among them)."""
    seen: set = set()
    order = adj if nodes is None else nodes
    n = len(adj) if nodes is None else len(nodes)
    for v in order:
        if v not in seen:
            c = _adj_bfs(adj, n - len(seen), v)
            seen.update(c)
            yield c


def _adj_copy(adj: dict, comp: set) -> dict:
    """`G.subgraph(comp).copy()` on a plain adjacency dict: the node order of networkx's subgraph view (the node set's
    own order when it is under half the graph, else the graph's) and every adjacency in the order the copy adds it."""
    ok = set(n for n in comp if n in adj)
    order = [n for n in ok if n in adj] if 2 * len(ok) < len(adj) else [n for n in adj if n in ok]
    H = {n: {} for n in order}
    for u in order:
        hu = H[u]
        for v, w in adj[u].items():
            if v in ok:
                hu[v] = w
                H[v][u] = w
    return H


class _AdjView:
    """The few nx.Graph methods `_simple_cycle` uses, over a plain adjacency dict."""
    __slots__ = ("_adj",)

    def __init__(self, adj: dict):
        self._adj = adj

    def number_of_nodes(self) -> int:
        return len(self._adj)

    def degree(self):
        return ((n, len(nb)) for n, nb in self._adj.items())

    @property
    def nodes(self):
        return self._adj.keys()

    def __getitem__(self, n):
        return self._adj[n]


def _adj_cycle_basis(H: dict) -> list:
    """networkx's `cycle_basis` (its node and adjacency order) on a plain adjacency dict."""
    gnodes = dict.fromkeys(H)
    cycles = []
    root = None
    while gnodes:
        if root is None:
            root = gnodes.popitem()[0]
        stack = [root]
        pred = {root: root}
        used = {root: set()}
        while stack:
            z = stack.pop()
            zused = used[z]
            for nbr in H[z]:
                if nbr not in used:
                    pred[nbr] = z
                    stack.append(nbr)
                    used[nbr] = {z}
                elif nbr == z:
                    cycles.append([z])
                elif nbr not in zused:
                    pn = used[nbr]
                    cycle = [nbr, z]
                    p = pred[z]
                    while p not in pn:
                        cycle.append(p)
                        p = pred[p]
                    cycle.append(p)
                    cycles.append(cycle)
                    used[nbr].add(z)
        for node in pred:
            gnodes.pop(node, None)
        root = None
    return cycles


def _adj_ring_cycle(H: dict) -> Optional[list[Pt]]:
    """`_ring_cycle` of one component (a connected H): a plain cycle; else, only when it has exactly one cycle (as
    many edges as nodes), that cycle when it carries ≥ RING_MIN_SHARE of the length — the two weighted sizes summed
    in networkx's order (its subgraph view's node order rule), so the same floats are compared; else None."""
    cyc = _simple_cycle(_AdjView(H))
    if cyc is not None:
        return cyc
    if sum(len(nb) for nb in H.values()) != 2 * len(H):
        return None                                # a tree, or more than one cycle: cycle_basis gives ≠ 1
    basis = _adj_cycle_basis(H)
    if len(basis) != 1 or len(basis[0]) < 3:
        return None
    ok = set(n for n in basis[0] if n in H)
    order = [n for n in ok if n in H] if 2 * len(ok) < len(H) else [n for n in H if n in ok]
    C = {n: {v: w for v, w in H[n].items() if v in ok} for n in order}
    total = sum(sum(nb.values()) + False for nb in H.values()) / 2
    if total <= 0 or sum(sum(nb.values()) + False for nb in C.values()) / 2 < RING_MIN_SHARE * total:
        return None
    return _simple_cycle(_AdjView(C))


def _adj_dijkstra(adj: dict, source) -> tuple[dict, dict]:
    """(distances, predecessors) from `source`: networkx's `_dijkstra_multisource` step for step (heap of (distance,
    counter, node), a node's path set at its last strict improvement)."""
    from heapq import heappop, heappush
    from itertools import count
    dist: dict = {}
    seen = {source: 0}
    pred: dict = {}
    c = count()
    fringe = [(0, next(c), source)]
    while fringe:
        dist_v, _, v = heappop(fringe)
        if v in dist:
            continue
        dist[v] = dist_v
        for u, cost in adj[v].items():
            vu = dist_v + cost
            if u in dist:
                if vu < dist[u]:
                    raise ValueError("Contradictory paths found:", "negative weights?")
            elif u not in seen or vu < seen[u]:
                seen[u] = vu
                heappush(fringe, (vu, next(c), u))
                pred[u] = v
    return dist, pred


def _adj_longest_path(H: dict, nodes) -> tuple[list[Pt], float]:
    """`_longest_path` of the component `nodes` of H."""
    src = min(nodes)
    d, _ = _adj_dijkstra(H, src)
    far = min(d, key=lambda n: (-round(d[n], 12), n))
    d2, pred = _adj_dijkstra(H, far)
    far2 = min(d2, key=lambda n: (-round(d2[n], 12), n))
    path = [far2]
    while path[-1] != far:
        path.append(pred[path[-1]])
    path.reverse()
    return path, d2[far2]


def _adj_path_cover(H: dict, min_len: float) -> list[list[Pt]]:
    """`_path_cover` on a plain adjacency dict (H is consumed)."""
    import heapq
    heap: list = []

    def push(nodes) -> None:
        if not any(H[n] for n in nodes):
            return
        path, length = _adj_longest_path(H, nodes)
        heapq.heappush(heap, (-round(length, 12), min(nodes), path, length, tuple(nodes)))

    for comp in sorted(_adj_components(H), key=min):
        push(comp)
    out: list[list[Pt]] = []
    while heap:
        _, _, path, length, nodes = heapq.heappop(heap)
        if length < min_len or len(path) < 2:
            break
        for u, v in zip(path, path[1:]):
            nu = H.get(u)
            if nu is not None and v in nu:
                del nu[v]
                if u != v:
                    del H[v][u]
        rem = [n for n in nodes if n in H]
        for n in [n for n in rem if not H[n]]:
            del H[n]
        left = [n for n in rem if n in H]
        if left:
            for comp in sorted(_adj_components(H, left), key=min):
                push(comp)
        out.append(path)
    return out


CANON_COLLINEAR_MM = 1e-7    # v0.4 (S3): vertices within 0.1 nm of the line through their neighbours are dropped


def _canonical_ring(ring) -> np.ndarray:
    """Ring coordinates (closed) in a canonical form for the medial-axis samples (v0.4, S3): collinear vertices
    removed and the ring started at its smallest (x, y) vertex.  A vertical prism wall made of triangles slices
    into the SAME polygon on every layer, but its collinear vertices (where the plane crosses the diagonal
    edges) slide along the straight sides from layer to layer (cable holder: 16 nm); sampled as they were,
    every layer got a different Voronoi graph and a different path cover."""
    c = np.asarray(ring.coords, dtype=float)
    if len(c) < 5:
        return c
    a = c[:-1]
    keep = np.ones(len(a), dtype=bool)
    prev, nxt = np.roll(a, 1, axis=0), np.roll(a, -1, axis=0)
    chord = nxt - prev
    cl = np.hypot(chord[:, 0], chord[:, 1])
    cross = np.abs(chord[:, 0] * (a[:, 1] - prev[:, 1]) - chord[:, 1] * (a[:, 0] - prev[:, 0]))
    dot = (a - prev) * chord
    between = (dot.sum(axis=1) > 0) & (((nxt - a) * chord).sum(axis=1) > 0)
    keep &= ~((cl > 0) & (cross <= CANON_COLLINEAR_MM * cl) & between)
    if keep.sum() < 3:
        return c
    a = a[keep]
    i = int(np.lexsort((np.round(a[:, 1], 12), np.round(a[:, 0], 12)))[0])
    a = np.roll(a, -i, axis=0)
    return np.vstack([a, a[:1]])


def _voronoi_ok(pts: np.ndarray) -> bool:
    """A point set GEOS can build a Voronoi diagram of: ≥ 3 distinct points that are not collinear.
    (GEOS raises "point array must contain 0 or >1 elements" on degenerate sets — seen on the desktop.)"""
    if len(pts) < 4 or not np.all(np.isfinite(pts)):
        return False
    u = np.unique(np.round(pts, 9), axis=0)
    if len(u) < 3:
        return False
    c = u - u.mean(axis=0)
    sv = np.linalg.svd(c, compute_uv=False)
    return bool(sv[-1] > 1e-9 * max(sv[0], 1e-12) and sv[-1] > 1e-12)


def _mid_ring(poly: Polygon, cyc: Optional[list[Pt]]) -> Optional[list[Pt]]:
    """Fix round A1: the centreline of a ring wall rebuilt from the polygon itself — the midpoints between
    every boundary vertex and its nearest point on the opposite boundary (exterior ↔ the one hole), ordered
    along the Voronoi cycle.  The Voronoi nodes of densified boundary samples wobble by up to ~1 µm from
    layer to layer (measured: 0.85 µm on a 45° cone), which alone made printable cones FAIL SUPPORT; the
    midpoints of the slice's own vertices are consistent between layers (identical vertex angles on a
    revolved mesh → the step between two layers' rings is exactly the wall's growth).  Closed (first point
    repeated); None when the polygon is not a one-hole annulus or the result is degenerate."""
    if len(poly.interiors) != 1 or cyc is None or len(cyc) < 4:
        return None
    ext, hole = poly.exterior, poly.interiors[0]
    se = np.asarray(ext.coords)[:-1]
    sh = np.asarray(hole.coords)[:-1]
    if len(se) < 3 or len(sh) < 3:
        return None
    ne = shapely.get_coordinates(shapely.shortest_line(shapely.points(se), hole)).reshape(-1, 2, 2)[:, 1]
    nh = shapely.get_coordinates(shapely.shortest_line(shapely.points(sh), ext)).reshape(-1, 2, 2)[:, 1]
    mids = np.vstack([(se + ne) / 2.0, (sh + nh) / 2.0])
    guide = LineString(cyc)
    t = shapely.line_locate_point(guide, shapely.points(mids))
    m = mids[np.argsort(t, kind="stable")]
    keep = np.ones(len(m), dtype=bool)
    keep[1:] = np.hypot(*(m[1:] - m[:-1]).T) > 1e-7                    # 0.1 nm duplicates
    m = m[keep]
    if len(m) > 1 and math.hypot(*(m[0] - m[-1])) <= 1e-7:
        m = m[:-1]
    if len(m) < 3:
        return None
    ring = [(float(x), float(y)) for x, y in m]
    return ring + [ring[0]]


RING_MIN_COVER = 0.95         # [ASSUMED] (2026-10-24): a one-hole ring's bead should cover ≥ 95 % of the section
RING_OFFSET_MARGIN_DROPLETS = 1.0 / 60.0   # offset rings sit (w/2 − w/60) from their contour, w = the bead width


def _ring_cover(poly: Polygon, ring: list[Pt], w: float) -> float:
    """Share of the section under a bead of width w along the ring (w = the printed line width)."""
    return float(LineString(ring).buffer(w / 2.0, quad_segs=8).intersection(poly).area / poly.area) if poly.area > 0 else 0.0


def _offset_ring(poly: Polygon, w: float, side: str) -> Optional[list[Pt]]:
    """The hole grown (side "hole") or the exterior shrunk (side "exterior") by w/2 − margin (w = bead width): a ring
    whose bead edge runs along that contour (closed, first point repeated); None when it is not one closed loop."""
    off = w / 2.0 - RING_OFFSET_MARGIN_DROPLETS * w
    g = Polygon(poly.interiors[0]).buffer(off, quad_segs=8) if side == "hole" else \
        Polygon(poly.exterior).buffer(-off, quad_segs=8)
    parts = [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and not q.is_empty]
    if not parts:
        return None
    c = [(float(x), float(y)) for x, y in max(parts, key=lambda q: q.area).exterior.coords]
    return c if len(c) >= 4 else None


def _best_covering_ring(poly: Polygon, ring: list[Pt], d: float) -> list[Pt]:
    # d = the bead (printed line) width
    """Keep the centred ring when its bead covers ≥ RING_MIN_COVER of the section; otherwise the ring offset from
    the hole or from the exterior (bead edge on that contour) if one of them reaches it — on the Sand dune vase the
    exterior has ~8 µm dune fins that a centred 30 µm bead misses (centred 94–96.5 %, hole-offset 98.4–98.6 %).  A
    ring wider than one bead (a 50 µm cone wall) is covered by neither and stays centred (one ring) (ours)."""
    c0 = _ring_cover(poly, ring, d)
    if c0 >= RING_MIN_COVER:
        return ring
    best, cb = ring, c0
    for side in ("hole", "exterior"):
        r = _offset_ring(poly, d, side)
        if r is None:
            continue
        c = _ring_cover(poly, r, d)
        if c > cb + 1e-9:
            best, cb = r, c
    return best if cb >= RING_MIN_COVER else ring


GUIDED_RING_ITER = 2          # [ASSUMED] centring rounds of `_guided_ring` (ours)
CENTRE_BISECT = 20            # bisection steps per round (resolution ~ wall width / 2^20, < 0.1 nm)


def _ring_dist(ring):
    """Vectorised distance to a ring (STRtree of its segments) and, on request, the nearest points on it."""
    c = np.asarray(ring.coords, dtype=float)
    segs = shapely.linestrings(np.stack([c[:-1], c[1:]], axis=1))
    tree = shapely.STRtree(segs)

    def near(xy: np.ndarray, points: bool = True):
        pts = shapely.points(xy)
        (src, tgt), dd = tree.query_nearest(pts, return_distance=True, all_matches=False)
        dist = np.empty(len(xy))
        dist[src] = dd
        if not points:
            return dist, None
        nearest = np.empty((len(xy), 2))
        nearest[src] = shapely.get_coordinates(shapely.shortest_line(pts[src], segs[tgt])).reshape(-1, 2, 2)[:, 1]
        return dist, nearest
    return near


def _centre_between(xy: np.ndarray, ext, hole) -> np.ndarray:
    """Points moved onto the medial line of the wall between `ext` and `hole`: on the segment from each point's
    nearest hole point to its nearest exterior point, the place where both distances are equal (bisection; the
    difference d_ext − d_hole decreases monotonically along that segment).  GUIDED_RING_ITER rounds (ours, v0.4)."""
    ne, nh = _ring_dist(ext), _ring_dist(hole)
    m = np.asarray(xy, dtype=float)
    for _ in range(GUIDED_RING_ITER):
        _, pe = ne(m)
        _, ph = nh(m)
        lo, hi = np.zeros(len(m)), np.ones(len(m))
        for _ in range(CENTRE_BISECT):
            t = (lo + hi) / 2.0
            x = ph + (pe - ph) * t[:, None]
            de, _ = ne(x, points=False)
            dh, _ = nh(x, points=False)
            closer_to_hole = dh < de
            lo = np.where(closer_to_hole, t, lo)
            hi = np.where(closer_to_hole, hi, t)
        m = ph + (pe - ph) * ((lo + hi) / 2.0)[:, None]
    return m


def _guided_ring(poly: Polygon, d: float) -> Optional[list[Pt]]:
    """v0.4: the centreline ring of a one-hole thin section WITHOUT a Voronoi cycle to follow (a wavy, locally very
    thin ring: the vase).  Guide = the hole grown by half the mean width (a closed curve near the middle of the wall,
    smoothed by the round buffer), sampled every min(w/2, d/4); each sample is moved onto the medial line
    (`_centre_between`: equal distance to the exterior and the hole), in guide order — so the ring is ordered,
    centred and smooth whatever the local width (ours).  Closed
    (first point repeated); None when degenerate."""
    if len(poly.interiors) != 1 or poly.length <= 0:
        return None
    ext, hole = poly.exterior, poly.interiors[0]
    w = 2.0 * poly.area / poly.length
    g = Polygon(hole).buffer(w / 2.0, quad_segs=8)
    parts = [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and not q.is_empty]
    if not parts:
        return None
    guide = max(parts, key=lambda q: q.area).exterior
    step = max(min(w / 2.0, d / 4.0), 1e-6)
    gl = LineString(guide.coords)
    n_s = max(8, int(math.ceil(gl.length / step)))
    gp = shapely.get_coordinates(shapely.line_interpolate_point(gl, np.arange(n_s) * (gl.length / n_s)))
    if len(gp) < 3:
        return None
    m = _centre_between(gp, ext, hole)
    keep = np.ones(len(m), dtype=bool)
    keep[1:] = np.hypot(*(m[1:] - m[:-1]).T) > 1e-7
    m = m[keep]
    if len(m) > 1 and math.hypot(*(m[0] - m[-1])) <= 1e-7:
        m = m[:-1]
    if len(m) < 3:
        return None
    ring = [(float(x), float(y)) for x, y in m]
    return ring + [ring[0]]


def _prune_spurs(G: nx.Graph, clear: dict, min_clear: float, max_len: float) -> None:
    """Iteratively remove leaf nodes closer to the boundary than `min_clear`,
    but never strip more than `max_len` of chain from one tip (keeps tapers)."""
    pruned: dict = {}
    changed = True
    while changed and G.number_of_edges():
        changed = False
        for n in [n for n in G.nodes if G.degree(n) == 1]:
            # v0.3 fix: a 2-node component lists BOTH ends as leaves; once one is removed the other has
            # degree 0 — v0.2.1 then raised StopIteration (seen on a real 162k-face test plate at its
            # min-printable scale).  Only that case changes: it now keeps the isolated node.
            if n not in G or G.degree(n) != 1 or clear[n] >= min_clear:
                continue
            nb = next(iter(G[n]))
            acc = pruned.get(n, 0.0) + G[n][nb]["weight"]
            if acc > max_len:
                continue
            pruned[nb] = max(pruned.get(nb, 0.0), acc)
            G.remove_node(n)
            changed = True


def _trim_tips(path: list[Pt], clear: dict, max_len: float) -> list[Pt]:
    """Cut the residual corner spur at each end: walk inward while clearance is
    still rising (a spur runs from a corner, clearance 0, to the medial junction,
    clearance w/2) but never remove more than `max_len` of path per tip."""
    def cut(p: list[Pt]) -> list[Pt]:
        i, acc = 0, 0.0
        while i + 1 < len(p) - 1 and clear.get(p[i + 1], 0.0) > clear.get(p[i], 0.0) * 1.001:
            step = math.dist(p[i], p[i + 1])
            if acc + step > max_len:
                break
            acc += step
            i += 1
        return p[i:]
    return cut(cut(path)[::-1])[::-1]


def _simple_cycle(H: nx.Graph) -> Optional[list[Pt]]:
    """Node sequence of H if H is one simple cycle (every node degree 2), closed (first == last),
    starting at the smallest (x, y) node and walking toward its smaller neighbour; else None."""
    if H.number_of_nodes() < 3 or any(deg != 2 for _, deg in H.degree()):
        return None
    start = min(H.nodes)
    prev, cur = start, min(H[start])
    seq = [start]
    while cur != start:
        seq.append(cur)
        nxt = [n for n in H[cur] if n != prev]
        if not nxt:
            return None
        prev, cur = cur, nxt[0]
        if len(seq) > H.number_of_nodes():
            return None
    return seq + [start]


RING_MIN_SHARE = 0.9   # a component whose single cycle carries ≥ 90 % of its length is a ring wall


def _ring_cycle(H: nx.Graph) -> Optional[list[Pt]]:
    """Ring wall (one continuous ring per layer): if H is a simple cycle, or
    has exactly ONE cycle carrying ≥ RING_MIN_SHARE of its edge length (the rest = residual spurs),
    return that cycle closed; else None (the longest-path cover handles branched walls)."""
    cyc = _simple_cycle(H)
    if cyc is not None:
        return cyc
    basis = nx.cycle_basis(H)
    if len(basis) != 1 or len(basis[0]) < 3:
        return None
    C = H.subgraph(basis[0])
    total = H.size(weight="weight")
    if total <= 0 or C.size(weight="weight") < RING_MIN_SHARE * total:
        return None
    return _simple_cycle(C)


def _path_cover(H: nx.Graph, min_len: float) -> list[list[Pt]]:
    """Cover a medial-axis graph by its longest paths: repeatedly take the LONGEST remaining path of ANY component
    (≥ min_len), remove its edges, re-measure only the pieces it split (v0.4, S3).

    v0.2–v0.3 took the longest path of the component holding the first node and stopped as soon as that one was
    short — once the first removal split the graph, every other piece could be lost: the cable holder kept
    1.09 mm of its 2.3 mm wall centreline, the vase ~40 %; which pieces survived depended on the node order
    (so on the slice's vertex positions)."""
    import heapq
    heap: list = []

    def push(nodes) -> None:
        sub = H.subgraph(nodes)
        if sub.number_of_edges() == 0:
            return
        path, length = _longest_path(sub)
        heapq.heappush(heap, (-round(length, 12), min(nodes), path, length, tuple(nodes)))

    for comp in sorted(nx.connected_components(H), key=min):
        push(comp)
    out: list[list[Pt]] = []
    while heap:
        _, _, path, length, nodes = heapq.heappop(heap)
        if length < min_len or len(path) < 2:
            break                                  # the longest remaining piece is short: so are all the others
        H.remove_edges_from(zip(path, path[1:]))
        rem = [n for n in nodes if n in H]
        H.remove_nodes_from([n for n in rem if H.degree(n) == 0])
        left = [n for n in rem if n in H]
        if left:
            for comp in sorted(nx.connected_components(H.subgraph(left)), key=min):
                push(comp)
        out.append(path)
    return out


def _longest_path(H: nx.Graph) -> tuple[list[Pt], float]:
    """Graph diameter path by two Dijkstra sweeps.  v0.4 (S3): deterministic for the same geometry whatever the
    node insertion order — the sweep starts at the smallest node and distance ties go to the smaller node
    (distances rounded to 1e-12 mm), so two identical sections get the same path cover."""
    src = min(H.nodes)
    d = nx.single_source_dijkstra_path_length(H, src)
    far = min(d, key=lambda n: (-round(d[n], 12), n))
    d2, paths = nx.single_source_dijkstra(H, far)
    far2 = min(d2, key=lambda n: (-round(d2[n], 12), n))
    return paths[far2], d2[far2]


# --------------------------------------------------------------------------- #
# PathFeature builders
# --------------------------------------------------------------------------- #
def _ring_path(ring, tol: float, k: int, pid: str) -> PathFeature:
    coords = list(ring.simplify(tol, preserve_topology=True).coords)[:-1]
    if len(coords) < 3:
        coords = list(ring.coords)[:-1]
    verts = [(float(x), float(y)) for x, y in coords]
    return PathFeature(k=k, kind="outline", vertices=verts, bulges=[0.0] * len(verts),
                       closed=True, layer_name="OUTLINE", id=pid)


def _open_path(verts: list[Pt], k: int, kind: str, layer: str, pid: str, tol: float) -> Optional[PathFeature]:
    ls = LineString(verts).simplify(tol, preserve_topology=False)
    v = [(float(x), float(y)) for x, y in ls.coords]
    if len(v) < 2:
        return None
    return PathFeature(k=k, kind=kind, vertices=v, bulges=[0.0] * len(v), closed=False, layer_name=layer, id=pid)


RING_MIN_MEAN_SPACING_DROPLETS = 0.25   # [ASSUMED] density guard for ring simplification (see below)


def _start_at_corner(v: list[Pt]) -> list[Pt]:
    """Closed ring (first point repeated) rotated to start at its sharpest vertex (largest turning angle;
    ties → first), so the simplification's fixed end point is a real corner, not a collinear point."""
    a = np.asarray(v[:-1], dtype=float)
    if len(a) < 3:
        return v
    d1 = a - np.roll(a, 1, axis=0)
    d2 = np.roll(a, -1, axis=0) - a
    turn = np.abs(np.arctan2(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], (d1 * d2).sum(axis=1)))
    i = int(np.argmax(np.round(turn, 9)))
    b = np.roll(a, -i, axis=0)
    out = [(float(x), float(y)) for x, y in b]
    return out + [out[0]]


def _closed_ring_feature(v: list[Pt], k: int, pid: str, ring_tol: float, tol: Optional[float] = None,
                         d: Optional[float] = None) -> PathFeature:
    """Closed ring wall (first point repeated in `v`) → one closed LWPOLYLINE, simplified only by
    `ring_tol` (removes collinear points; see ring_tolerance_mm).  Density guard: when that leaves the
    vertices closer than droplet/4 on average (a finely faceted mesh, e.g. the Eiffel's platform frames:
    850 vertices on a 0.4 mm ring), the ring is simplified with the normal path tolerance `tol` instead
    (v0.2 behaviour; the A1 guarantee — identical vertex angles from layer to layer — then no longer
    holds exactly, see docs/classify_rules.md §4)."""
    line = LineString(_start_at_corner(v))
    ring = line.simplify(ring_tol, preserve_topology=True)
    use = ring_tol
    if (tol is not None and d is not None and len(ring.coords) > 4
            and line.length / (len(ring.coords) - 1) < RING_MIN_MEAN_SPACING_DROPLETS * d):
        ring, use = line.simplify(tol, preserve_topology=True), tol
    c = [(float(x), float(y)) for x, y in ring.coords][:-1]
    if len(c) > 3:                                   # DP keeps a LineString's end point: drop it if collinear
        (x0, y0), (x1, y1), (x2, y2) = c[-1], c[0], c[1]
        chord = math.hypot(x2 - x0, y2 - y0)
        if chord > 0 and abs((x2 - x0) * (y0 - y1) - (x0 - x1) * (y2 - y0)) / chord <= use:
            c = c[1:]
    if len(c) < 3:
        c = [(float(x), float(y)) for x, y in v[:-1]]
    return PathFeature(k=k, kind="wall", vertices=c, bulges=[0.0] * len(c), closed=True,
                       layer_name="PATH", id=pid)


WIDE_WALL_DROPLETS = 1.05    # [ASSUMED] a wall whose widest point is more than this × the printed LINE width (55 µm
                             # preset) cannot be covered by one trace
#: v0.4 (S3, coverage): "centreline" = SPEC A.2 (one centreline per wall ≤ 2 droplets — a 40 µm wall gets ~75 % bead
#: coverage, pinned by blind tests b02 / b06); "loops" = walls wider than one bead (and not one-hole rings) get the
#: contour loops inset by droplet/2 (bead edge on the contour, like a thick wall's outer ring) plus the centreline
#: pieces those loops do not reach (thinner parts) — ≥ 95 % coverage, more features.  For the maintainer to choose.
WIDE_WALLS_DEFAULT = "centreline"


def _wide_wall_lines(poly: Polygon, d: float, notes: Optional[list[str]] = None,
                     lw: Optional[float] = None) -> Optional[list[list[Pt]]]:
    """`wide_walls="loops"`: closed loops of the polygon inset by lw/2 (exterior and holes of every part; lw = the
    printed line width) + the medial-axis pieces farther than a bead from those loops (≥ d/2 long).  None when the
    inset is empty (ours)."""
    lw = d if lw is None else lw
    inset = poly.buffer(-lw / 2.0, join_style="mitre", mitre_limit=10.0)
    loops: list[list[Pt]] = []
    for part in shapely.get_parts(inset):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        for ring in [part.exterior, *part.interiors]:
            c = [(float(x), float(y)) for x, y in ring.coords]
            if len(c) >= 4 and LineString(c).length >= d / 2.0:
                loops.append(c)
    if not loops:
        return None
    bead = shapely.union_all([LineString(c).buffer(lw / 2.0, quad_segs=8) for c in loops])
    out = list(loops)
    for line in wall_centrelines(poly, d, notes=notes, line_width_mm=lw):
        for g in shapely.get_parts(LineString(line).difference(bead)):
            if g.geom_type == "LineString" and g.length >= d / 2.0:
                out.append([(float(x), float(y)) for x, y in g.coords])
    return out


#: v0.6: boundary samples for the centreline of a section thinner than one droplet (widened strokes) [ASSUMED] (ours)
SUBDROPLET_MAX_POINTS = 12000


def _wall_paths(s: _Shape, k: int, i: int, d: float, tol: float, flags: list[Flag],
                ring_tol: Optional[float] = None, wide_walls: str = WIDE_WALLS_DEFAULT,
                lw: Optional[float] = None) -> list[PathFeature]:
    ring_tol = tol if ring_tol is None else ring_tol
    lw = d if lw is None else lw
    notes: list[str] = []
    lines = None
    # v0.6: a section thinner than one droplet on average (a widened sub-trace stroke, slicer.widen) is sampled up to
    # SUBDROPLET_MAX_POINTS boundary points; if even that is coarser than wanted the note is INFO — the one-trace bead
    # (≥ 1.8 × the stroke) covers the stroke wherever the approximate centreline runs
    thin = s.poly.length > 0 and 2.0 * s.poly.area / s.poly.length < d
    if (wide_walls == "loops" and len(s.poly.interiors) != 1
            and _max_inscribed_width(s.poly) > WIDE_WALL_DROPLETS * lw):
        lines = _wide_wall_lines(s.poly, d, notes=notes, lw=lw)
    if lines is None:
        lines = wall_centrelines(s.poly, d, notes=notes, line_width_mm=lw,
                                 max_points=SUBDROPLET_MAX_POINTS if thin else 3000)
    for n in notes:
        sev = Severity.INFO if thin and n.startswith("boundary sampled") else Severity.WARN
        flags.append(Flag(sev, "SKELETON", f"k={k}: {n}", k=k, xy_mm=(s.cx, s.cy)))
    feats = []
    for j, v in enumerate(lines):
        if len(v) >= 4 and v[0] == v[-1]:          # closed ring wall → one closed LWPOLYLINE
            feats.append(_closed_ring_feature(v, k, f"W{k}_{i}_{j}", ring_tol, tol, d))
        elif (f := _open_path(v, k, "wall", "PATH", f"W{k}_{i}_{j}", tol)):
            feats.append(f)
    if not feats:
        # A7: a section too small to carry a centreline (shorter than 2 droplets) is drawn without a warning; a real
        # failure (Voronoi error, or no centreline in a longer wall) warns and draws the outline.  v1.6 (rules card
        # 2026-11-10, D1 beside D2: narrower than one line → one line wide, centred): the small one is one trace along
        # its long axis through its middle, no longer its outline (whose bead stood half a line outside all round).
        # v1.6 fix 1: a compact bit taken off its drop (`_drops_jutting`) is one trace through its middle too —
        # never its outline, whose bead would stand half a line outside it, where its drop's disc stood
        too_small = polygon_mrr_dims(s.poly)[1] < 2.0 * d or s.drop_jut
        failed = any(n.startswith("medial axis") for n in notes)
        if failed or not too_small:
            flags.append(Flag(Severity.WARN, "SKELETON", f"k={k}: wall centreline not found, emitted outline "
                              "instead", k=k, xy_mm=(s.cx, s.cy)))
        seg = None if (failed or not too_small) else _centre_segment(s.poly)
        f = _open_path(seg, k, "wall", "PATH", f"W{k}_{i}_c", tol) if seg else None
        feats = [f] if f is not None else [_ring_path(s.poly.exterior, tol, k, f"W{k}_{i}_fallback")]
    return feats


def _centre_segment(poly: Polygon) -> Optional[list[Pt]]:
    """v1.6: the longest piece of the section's long axis (the line through its minimum rotated rectangle's centre,
    along its long side) inside it — the one trace of a section too small for a medial axis.  None when none."""
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    if len(c) < 5:
        return None
    e = c[1:5] - c[0:4]
    lens = np.hypot(e[:, 0], e[:, 1])
    j = int(np.argmax(lens))
    if not lens[j] > 0:
        return None
    u = e[j] / lens[j]
    m = c[:4].mean(axis=0)
    h = 0.5 * lens[j] + 1e-6
    cut = LineString([tuple(m - h * u), tuple(m + h * u)]).intersection(poly)
    pieces = [g for g in shapely.get_parts(cut) if g.geom_type == "LineString" and g.length > 0]
    if not pieces:
        return None
    g = max(pieces, key=lambda q: q.length)
    return [(float(x), float(y)) for x, y in g.coords]


# --------------------------------------------------------------------------- #
# leaning thin annular walls (fix round A3): un-tilt the width, ONE closed ring
# --------------------------------------------------------------------------- #
TILT_WALL_MIN_LEAN_DEG = 15.0        # [ASSUMED] flatter than this a section is a plate, not a leaning wall
TILT_WALL_WINDOW = 3                 # layers each side for the growth (lean) estimate, as for struts
TILT_GROWTH_EPS = 1e-6               # |growth| (mm per mm of z) below this = vertical (no overhang side)


@dataclass
class _TiltRing:
    side: str            # "exterior" or "hole": the down-facing (overhanging) contour
    lean_deg: float      # lean of that contour from the substrate (ours, from the slices)
    delta_mm: float      # ring inset from that contour


def _contour_growth(s: _Shape, k: int, by_k: dict[int, list[_Shape]], z_of_k: dict[int, float],
                    hole: bool) -> Optional[float]:
    """Mean outward normal growth (mm per mm of z) of s's exterior (hole=False) or of its one hole
    (hole=True; positive = the hole widens), from the matching sections ±TILT_WALL_WINDOW layers away:
    Δarea / (perimeter · Δz), contiguous layers only.  None when no neighbour section matches."""
    ring = s.poly.interiors[0] if hole else s.poly.exterior
    ref = Polygon(ring)
    per = ring.length
    if per <= 0 or ref.area <= 0:
        return None
    rb = ref.bounds

    def area_at(j: int) -> Optional[float]:
        if j == k:
            return ref.area
        best, best_a = None, 0.0
        for t in by_k.get(j, []):
            tb = t.poly.bounds
            if tb[0] > rb[2] or tb[2] < rb[0] or tb[1] > rb[3] or tb[3] < rb[1]:
                continue
            cands = [Polygon(r) for r in t.poly.interiors] if hole else [Polygon(t.poly.exterior)]
            for c in cands:
                a = c.intersection(ref).area
                if a > best_a:
                    best, best_a = c, a
        return None if best is None else best.area

    lo = hi = k
    a_lo = a_hi = ref.area
    for sign in (-1, 1):
        for n in range(1, TILT_WALL_WINDOW + 1):
            j = k + sign * n
            a = area_at(j)
            if a is None or j not in z_of_k:
                break
            if sign < 0:
                lo, a_lo = j, a
            else:
                hi, a_hi = j, a
    if hi == lo or k not in z_of_k:
        return None
    dz = z_of_k[hi] - z_of_k[lo]
    if dz <= 0:
        return None
    return (a_hi - a_lo) / (per * dz)


def _tilt_ring(s: _Shape, k: int, by_k: dict[int, list[_Shape]], z_of_k: dict[int, float],
               d: float, lw: Optional[float] = None, dep: Optional[float] = None) -> Optional[_TiltRing]:
    """A one-hole section that is too wide for the wall rule as sliced, but whose TRUE thickness
    (slice width × sin θ, θ = lean of its down-facing contour) is ≤ 2 droplets: ONE closed ring
    (a bowl wall is one continuous ring).  [ASSUMED] rule, docs/classify_rules.md §4."""
    if len(s.poly.interiors) != 1:
        return None
    wd = d if dep is None else dep      # the width test reads the deposit size (`model.deposit_mm`); the ring's place d
    s_min = math.sin(math.radians(TILT_WALL_MIN_LEAN_DEG))
    if not is_thinner_than(s.poly, WALL_MAX_WIDTH_DROPLETS * wd / s_min):
        return None
    leans = []
    ge = _contour_growth(s, k, by_k, z_of_k, hole=False)
    if ge is not None and ge > TILT_GROWTH_EPS:                     # exterior grows: it faces down
        leans.append((math.degrees(math.atan2(1.0, ge)), "exterior"))
    gh = _contour_growth(s, k, by_k, z_of_k, hole=True)
    if gh is not None and gh < -TILT_GROWTH_EPS:                    # hole closes in: it faces down
        leans.append((math.degrees(math.atan2(1.0, -gh)), "hole"))
    if not leans:
        return None
    lean, side = min(leans)
    if lean < TILT_WALL_MIN_LEAN_DEG:
        return None
    if not is_thinner_than(s.poly, WALL_MAX_WIDTH_DROPLETS * wd / math.sin(math.radians(lean))):
        return None
    w = 2.0 * s.poly.area / s.poly.length if s.poly.length > 0 else 0.0     # mean slice width
    # v1.6 D3: the bead's edge on the down-facing contour is half the LINE in (was half a droplet: a 55 µm bead stood
    # 12.5 µm outside it); the ring still slides continuously onto the medial line as w → 2d
    delta = min(max(2.0 * d - w / 2.0, (lw or d) / 2.0), w / 2.0)
    return _TiltRing(side, lean, delta)


def _tilt_ring_path(s: _Shape, tr: _TiltRing, k: int, i: int, d: float, tol: float, ring_tol: float,
                    flags: list[Flag], lw: Optional[float] = None) -> list[PathFeature]:
    """The ring: the down-facing contour offset by δ into the wall, δ = clamp(2d − w/2, d/2, w/2) with w the
    mean slice width — the bead edge sits on that contour (like a thick wall's outer ring) when w ≥ 3d,
    and the ring slides continuously to the medial line as w → 2d (where the plain wall rule takes over).
    Falls back to the medial ring when the offset curve leaves the section."""
    if tr.side == "exterior":
        g = Polygon(s.poly.exterior).buffer(-tr.delta_mm, join_style="mitre", mitre_limit=10.0)
    else:
        g = Polygon(s.poly.interiors[0]).buffer(tr.delta_mm, join_style="mitre", mitre_limit=10.0)
    parts = [p for p in (list(g.geoms) if g.geom_type == "MultiPolygon" else [g])
             if p.geom_type == "Polygon" and not p.is_empty]
    if parts:
        ring = max(parts, key=lambda p: p.area).exterior
        if s.poly.buffer(1e-6).contains(ring):
            v = [(float(x), float(y)) for x, y in ring.coords]
            return [_closed_ring_feature(v, k, f"W{k}_{i}_t", ring_tol, tol, d)]
    return _wall_paths(s, k, i, d, tol, flags, ring_tol, lw=lw)


def _thick_wall_paths(s: _Shape, k: int, i: int, d: float, pitch: float, tol: float,
                      lw: Optional[float] = None) -> list[PathFeature]:
    """v1.6 D3: the rings start half the printed LINE width inside the contour, so the outer
    bead's edge lands on it (before: half a droplet — a 55 µm bead stood 12.5 µm out on each side)."""
    feats = []
    for j, (verts, closed) in enumerate(concentric_fill(s.poly, lw or d, pitch, tol)):
        if len(verts) < 2:
            continue
        feats.append(PathFeature(k=k, kind="wall", vertices=verts, bulges=[0.0] * len(verts), closed=closed,
                                 layer_name="PATH", id=f"W{k}_{i}_c{j}"))
    return feats


def inset_section(poly: Polygon, lw: float) -> Optional[Polygon]:
    """v0.8: the polygon whose boundary carries the outline bead's CENTRE when its outer edge must land on the design
    contour — `poly` shrunk by half the printed line width (holes grow by as much).  None when the inset would change
    the section's topology (it vanishes, splits at a neck narrower than one line width, or a hole breaks through to the
    outside) — such a section keeps its outline on the contour (counted as `edge_fallback`)."""
    if not lw or lw <= 0:
        return None
    q = poly.buffer(-lw / 2.0, quad_segs=8)
    if q.is_empty or q.geom_type != "Polygon" or len(q.interiors) != len(poly.interiors):
        return None
    return q


#: v1.5 E1: parts and holes below (this × the line width)² of a built outline are numerical slivers [ASSUMED] (ours)
EDGE_SLIVER_LINES = 0.05


def _in_ring(r, pts) -> list:
    """Indices of the section's hole points (`pts` = (points, STRtree) from `_hole_points`) inside the ring `r` (a hole of
    a built outline)."""
    P, tree = pts
    R = Polygon(r)
    cand = tree.query(R) if tree is not None else np.arange(len(P))
    if not len(cand):
        return []
    return [int(j) for j, ok in zip(cand.tolist(), shapely.contains(R, P[cand]).tolist()) if ok]


def _hole_points(poly: Polygon):
    """One point inside each hole of `poly`, with an STRtree over them (for `_tidy` / `_alone`)."""
    P = np.array([Polygon(h).representative_point() for h in poly.interiors], dtype=object)
    return P, (shapely.STRtree(P) if len(P) else None)


def _tidy(q, pts, tiny: float):
    """`q` without slivers (parts below `tiny`) and without pockets — holes that enclose none of the section's holes
    (`pts` = `_hole_points`: a pocket is material cut off where the outline steps between inset and contour, so it is
    filled).  A Polygon, a MultiPolygon (largest part first) or None."""
    if q is None or q.is_empty:
        return None
    parts = []
    for p in sorted((g for g in shapely.get_parts(q) if g.geom_type == "Polygon" and g.area > tiny),
                    key=lambda g: -g.area):
        holes = [r for r in p.interiors if _in_ring(r, pts)]
        parts.append(p if len(holes) == len(p.interiors) else Polygon(p.exterior, holes))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def _alone(q, pts) -> set:
    """Indices of the section's holes (`pts` = `_hole_points`) that lie in a hole of `q` holding no other of them."""
    out = set()
    for p in shapely.get_parts(q):
        for r in getattr(p, "interiors", []):
            inside = _in_ring(r, pts)
            if len(inside) == 1:
                out.add(inside[0])
    return out


def _thin_links(poly: Polygon, q0, lw: float, tiny: float) -> list:
    """The parts of `poly` that the beads of its full inset do not reach (poly − (q0 ⊕ L/2)) and that cut the print: a
    piece touching the outline on two separate stretches (a neck, or a wall between a hole and the outside or between
    two holes, thinner than one line over some length), or two pieces on the two sides of such a wall less than L/2
    apart (the inset's beads meet across it and print it that thin: the manta wing tip's 53.6 µm loop wall printed
    23 µm).  A sharp corner, a branch leaving the print (`widen.find_thin_walls` traces those, as before) or a sliver
    touches the outline on one stretch only."""
    r = lw / 2.0
    cover = q0.buffer(r, quad_segs=8) if (q0 is not None and not q0.is_empty) else None
    rest = poly.difference(cover) if cover is not None else poly
    if rest.is_empty:
        return []
    eps = max(lw * 1e-3, 1e-7)
    near = poly.boundary.buffer(eps, quad_segs=2)
    edge = poly.boundary
    pieces, touch = [], []
    for P in shapely.get_parts(rest):
        if P.geom_type != "Polygon" or P.area <= tiny:
            continue
        t = P.boundary.intersection(near)
        if t.is_empty:
            continue
        pieces.append(P)
        touch.append(t.buffer(eps / 2.0, quad_segs=2))
    if not pieces:
        return []
    parent = list(range(len(pieces)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    if len(pieces) > 1:
        tree = shapely.STRtree(pieces)
        for i, P in enumerate(pieces):
            for j in tree.query(P, predicate="dwithin", distance=r).tolist():
                if j <= i:
                    continue
                pa, pb = shapely.ops.nearest_points(P, pieces[j])
                gap = pa.distance(pb)
                mid = shapely.Point((pa.x + pb.x) / 2.0, (pa.y + pb.y) / 2.0)
                # across a wall (the midpoint well inside the material), not two corners along one edge
                if gap > eps and poly.contains(mid) and mid.distance(edge) >= 0.25 * gap:
                    parent[find(i)] = find(j)
    groups: dict = {}
    for i in range(len(pieces)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        t = touch[idx[0]] if len(idx) == 1 else shapely.union_all([touch[i] for i in idx])
        if len(shapely.get_parts(t)) >= 2:
            out += [pieces[i] for i in idx]
    return out


def _partial_inset(poly: Polygon, q0, links: list, lw: float, tiny: float, pts):
    """v1.5 E1: a section whose full inset leaves thin links (`_thin_links`) unprinted: inset everywhere, and within one
    line of each link the outline stays on the design — the holes' side still inset where the wall allows it (the hole
    keeps its width; the bead stands out on the outside), else on the contour on both sides (as the whole section did
    before 1.5).  Accepted when every hole a link borders is a hole of its own again.  None otherwise."""
    N = shapely.union_all(links).buffer(lw, quad_segs=8)
    eps = max(lw * 1e-3, 1e-7)
    holes = [Polygon(h) for h in poly.interiors]
    need: set = set()                                  # the holes a link borders: each must be a hole of its own again
    if holes:
        a, b = shapely.STRtree(holes).query(np.array(links, dtype=object), predicate="dwithin", distance=eps)
        need = set(b.tolist())
    A = poly.difference(shapely.union_all(holes).buffer(lw / 2.0, quad_segs=8)) if holes else None
    base = q0 if (q0 is not None and not q0.is_empty) else Polygon()
    for cand in ([A] if A is not None else []) + [poly]:
        q = _tidy(base.union(cand.intersection(N)), pts, tiny)
        if q is not None and need <= _alone(q, pts) and not _thin_links(poly, q, lw, tiny):
            return q
    return None


def edge_outline(poly: Polygon, lw: float, inset: bool = True, keep=None) -> tuple:
    """v1.5 E1 (the printed file as close to the 3D body as possible, clearing those ridges): (the region whose boundary carries the outline bead's CENTRE — a Polygon, or a MultiPolygon where the
    section's inset falls apart but its beads still join it —, how it was placed).

    ``inset``: the bead's outer edge on the design contour — `poly` shrunk by half the line width L ("inset", as
    `inset_section`).  Where a wall is thinner than one line that inset changes the section's topology; before 1.5 the
    WHOLE section then went back on the contour, on that layer only (the 27.5 µm ridges, and the manta wing tips' loop
    holes 55 µm narrower).  Now: when the beads of the inset still reach every part of the section (a wall a little
    under one line: the beads from both sides close it), the inset stays ("inset"); where a thin link is left unprinted,
    only the part within one line of it keeps its outline on the design (`_partial_inset`, "partial"); "fallback" =
    not even that: on the contour, as before.  Not ``inset``: on the contour ("contour").
    ``keep`` (optional): the kept-open space next to the section (`stack.meta["keep_open"]`: a pin's hole, the room a
    part rests in): its edge always gets the bead inside the material — (q − keep ⊕ L/2), or with a band one line wide
    round the kept space where the wall is thinner than half a line ("+keep"; "+keep_short" when not even that keeps
    the section's holes and parts).  An inset outline lies at least L/2 inside the section, so it never needs this."""
    if not lw or lw <= 0:
        return poly, ("fallback" if inset else "contour")
    tiny = (EDGE_SLIVER_LINES * lw) ** 2
    q, how = poly, "contour"
    pts = _hole_points(poly)
    if inset:
        q0 = poly.buffer(-lw / 2.0, quad_segs=8)
        if not q0.is_empty and q0.geom_type == "Polygon" and len(q0.interiors) == len(poly.interiors):
            return q0, "inset"
        links = _thin_links(poly, q0, lw, tiny)
        if not links:
            qt = _tidy(q0, pts, tiny)
            if qt is not None:
                return qt, "inset"
            return poly, "fallback"
        qp = _partial_inset(poly, q0, links, lw, tiny, pts)
        q, how = (qp, "partial") if qp is not None else (poly, "fallback")
    if keep is not None and not keep.is_empty:
        g = keep.buffer(lw / 2.0, quad_segs=8)
        if g.intersects(q):
            n_parts, alone = len(shapely.get_parts(q)), _alone(q, pts)

            def ok(c):
                return c is not None and len(shapely.get_parts(c)) == n_parts and alone <= _alone(c, pts)
            qk = _tidy(q.difference(g), pts, tiny)
            if not ok(qk):
                band = keep.buffer(lw, quad_segs=8).intersection(poly.buffer(lw / 2.0, quad_segs=8))
                qk = _tidy(q.union(band).difference(g), pts, tiny)
            if ok(qk):
                q, how = qk, how + "+keep"
            else:
                how += "+keep_short"
    return q, how


def _fill_paths(s: _Shape, k: int, i: int, d: float, pitch: float, tol: float, fill_style: str,
                counts: dict[str, int], lw: Optional[float] = None) -> list[PathFeature]:
    q, how = edge_outline(s.poly, lw or 0.0, s.edge == "inset", s.keep)
    base = how.split("+")[0]
    if base in ("inset", "partial"):
        counts["edge_inset"] += 1
        if base == "partial":
            counts["edge_partial"] += 1
    elif base == "fallback":
        counts["edge_fallback"] += 1
    else:
        counts["edge_contour"] += 1
    if how.endswith("+keep"):
        counts["edge_keep_open"] += 1
    elif how.endswith("+keep_short"):
        counts["edge_keep_short"] += 1
    out: list[PathFeature] = []
    for m, poly in enumerate(shapely.get_parts(q) if q is not s.poly else [s.poly]):
        tag = f"{i}" if m == 0 else f"{i}_p{m}"            # v1.5 E1: an inset in parts → one outline per part
        if poly is s.poly:
            short, long_ = s.short, s.long
        else:
            short, long_ = polygon_mrr_dims(poly)
        out += _outline_and_fill(poly, short, long_, k, tag, d, pitch, tol, fill_style, counts)
    return out


def _outline_and_fill(poly: Polygon, short: float, long_: float, k: int, tag: str, d: float, pitch: float, tol: float,
                      fill_style: str, counts: dict[str, int]) -> list[PathFeature]:
    out = [_ring_path(poly.exterior, tol, k, f"O{k}_{tag}")]
    out += [_ring_path(ring, tol, k, f"H{k}_{tag}_{j}") for j, ring in enumerate(poly.interiors)]
    counts["outline_paths"] += len(out)
    if fill_style == "none":
        return out
    sp = spiral_fill(poly, pitch, short, long_) if fill_style in ("auto", "spiral") else None
    if sp is not None:
        out.append(PathFeature(k=k, kind="fill", vertices=sp[0], bulges=sp[1], closed=False,
                               layer_name="FILL", id=f"F{k}_{tag}_spiral"))
        counts["fill_paths"] += 1
        return out
    stripes = raster_fill(poly, pitch, mrr_angle_deg(poly), d)
    feats = [f for j, v in enumerate(stripes) if (f := _open_path(v, k, "fill", "FILL", f"F{k}_{tag}_{j}", tol))]
    counts["fill_paths"] += len(feats)
    return out + feats


#: v0.8 (fill outlines follow the design): where a
#: fill section's outline bead sits — "contour" (v0.1–v0.7: centred ON the design contour, the print L/2 wider all
#: round, holes and gaps L narrower — full coverage), "inset" (centred L/2 inside: the bead's outer edge lands on the
#: design contour, holes and gaps keep their size), "auto" (the pipeline default: inset where the design has holes or a
#: neighbour closer than the clearance + one line width — a pattern to keep; on the contour for solid isolated
#: sections — a functional pad wants the coverage)
EDGE_MODES = ("auto", "inset", "contour")


def _max_inscribed_width(poly: Polygon) -> float:
    """Diameter of the maximum inscribed circle (shapely ≥ 2.1; polylabel fallback)."""
    tol = max(polygon_mrr_dims(poly)[0] * 1e-3, 1e-9)
    if hasattr(shapely, "maximum_inscribed_circle"):
        return 2.0 * float(shapely.maximum_inscribed_circle(poly, tol).length)
    from shapely.ops import polylabel           # pragma: no cover - shapely 2.0
    p = polylabel(poly, tol)
    return 2.0 * float(poly.exterior.distance(p) if not poly.interiors else poly.boundary.distance(p))


#: v0.4.1 (2026-10-25) [ASSUMED] — for the maintainer to confirm: a ONE-HOLE section (a ring: a bowl or vase wall) whose
#: widest point is at most this many printed line widths (1.5 × 55 µm = 82.5 µm) is a ring wall — ONE closed ring per
#: layer, not concentric loops.  Found on the vase at the v0.4 suggested size (×0.0151):
#: its 60–76 µm wall was a "thick wall" → one open loop + ~35 island loops per layer (31,690 features); one ring now
#: (941 features), the bead (55 µm) covering ~78 % of the 60–76 µm wall.  0 / None restores v0.4.
RING_WALL_MAX_LINES: Optional[float] = 1.5


def _is_ring_wall(s: _Shape, lw: Optional[float]) -> bool:
    """v0.4.1: a one-hole section no wider than RING_WALL_MAX_LINES printed line widths (checked after the
    leaning-ring test, which keeps its own placement, (2))."""
    return bool(lw is not None and RING_WALL_MAX_LINES and len(s.poly.interiors) == 1
                and is_thinner_than(s.poly, float(RING_WALL_MAX_LINES) * lw))


def _width_kind(s: _Shape, d: float, thick_walls: str) -> str:
    if is_thinner_than(s.poly, WALL_MAX_WIDTH_DROPLETS * d):
        return "wall"
    if thick_walls == "concentric" and is_thinner_than(s.poly, THICK_WALL_MAX_WIDTH_DROPLETS * d):
        w = _max_inscribed_width(s.poly)
        if w > 0 and s.poly.area / (w * w) >= THICK_WALL_MIN_ELONGATION:
            return "thick"
    return "fill"


def simplify_tolerance_mm(profile: ProcessProfile) -> float:
    """min(droplet/4, dz/tan(critical)/4) — the path simplification tolerance (mm)."""
    d = profile.droplet_mm
    crit = profile.critical_angle_deg
    if 0.0 < crit < 90.0:
        return min(d / 4.0, profile.layer_height_mm / math.tan(math.radians(crit)) / 4.0)
    return d / 4.0


RING_TOL_DIVISOR = 25.0   # closed ring walls: simplify by tol/25 (0.024 µm at 2 µm / 40°) — collinear points only


def ring_tolerance_mm(profile: ProcessProfile) -> float:
    """Simplification tolerance for closed ring walls (fix round A1): simplify_tolerance_mm / 25.  Two
    rings simplified differently (a 64-gon under a 128-gon) differ by the chord sag (0.47 µm at r ≈ 0.4 mm),
    which on a 45° cone (step 2.00 µm vs the 2.38 µm limit at 40°) was enough for a false SUPPORT FAIL; at
    tol/25 only collinear points go and every layer keeps the slice's own vertex angles."""
    return simplify_tolerance_mm(profile) / RING_TOL_DIVISOR


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
_COUNT_KEYS = ("pillar", "wall", "thick_wall", "fill", "wall_paths", "thick_wall_paths", "fill_paths",
               "outline_paths", "compact_over_pillar_max", "compact_over_pillar_max_all",
               "struts_wider_than_droplet", "leaning_ring_wall", "reused_sections",
               "edge_inset", "edge_contour", "edge_fallback", "edge_partial", "edge_keep_open", "edge_keep_short",
               "narrow_wall")
TILT_HALO = TILT_WALL_WINDOW          # neighbour layers a layer's pass reads (leaning-ring growth window)


@dataclass
class _PassCfg:
    """Per-run constants of the per-layer pass (picklable: sent with every worker chunk)."""
    d: float
    pmax: float
    pitch: float
    tol: float
    ring_tol: float
    fill_style: str
    thick_walls: str
    tilt_correction: bool
    wide_walls: str = "centreline"
    lw: Optional[float] = None       # printed line width of one trace (mm); None → droplet
    edge: str = "contour"            # v0.8: EDGE_MODES
    edge_gap: float = 0.0            # v0.8: "auto" insets a fill section with a neighbour closer than this (mm)
    dep: Optional[float] = None      # the deposit size of the wall rule (mm, `model.deposit_mm`); None → d


def _poly_paths(s: _Shape, k: int, i: int, cfg: _PassCfg) -> tuple[list[PathFeature], list[Flag], dict]:
    """Deposit paths of ONE non-strut section whose kind is already decided (v0.4: split out of the per-layer
    pass so a near-identical section can reuse them).  Returns (paths, generation flags, count deltas)."""
    d, pitch, tol, ring_tol = cfg.d, cfg.pitch, cfg.tol, cfg.ring_tol
    counts = dict.fromkeys(("wall_paths", "thick_wall_paths", "fill_paths", "outline_paths",
                            "leaning_ring_wall", "edge_inset", "edge_contour", "edge_fallback", "edge_partial",
                            "edge_keep_open", "edge_keep_short", "narrow_wall"), 0)
    flags: list[Flag] = []
    feats: list[PathFeature] = []
    if s.kind == "wall" and s.tilt is not None:
        feats = _tilt_ring_path(s, s.tilt, k, i, d, tol, ring_tol, flags, lw=cfg.lw)
        counts["leaning_ring_wall"] += 1
        counts["wall_paths"] += len(feats)
    elif s.kind == "wall":
        feats = _wall_paths(s, k, i, d, tol, flags, ring_tol, wide_walls=cfg.wide_walls, lw=cfg.lw)
        counts["wall_paths"] += len(feats)
        if cfg.lw and is_thinner_than(s.poly, cfg.lw / STRUT_WIDER_TOL):     # v1.6: prints one line wide (INFO)
            counts["narrow_wall"] += 1
    elif s.kind == "thick":
        feats = _thick_wall_paths(s, k, i, d, pitch, tol, cfg.lw)
        if not feats:                      # v1.6 D3: the inset by half a line vanished — under one line: a centre trace
            feats = _wall_paths(s, k, i, d, tol, flags, ring_tol, wide_walls=cfg.wide_walls, lw=cfg.lw)
            counts["wall_paths"] += len(feats)
            counts["narrow_wall"] += 1
        else:
            counts["thick_wall_paths"] += len(feats)
    elif s.kind == "fill":
        feats = _fill_paths(s, k, i, d, pitch, tol, cfg.fill_style, counts, cfg.lw)
    return feats, flags, counts


def _kind_key(s: _Shape) -> tuple:
    """What decides a section's paths besides its geometry (S3: reuse only when this matches)."""
    t = s.tilt
    keep = None if s.keep is None else shapely.to_wkb(s.keep, output_dimension=2)
    return (s.kind, None if t is None else (t.side, round(t.delta_mm, 9)), s.edge, keep)


#: v0.8 "auto": a hole smaller than (this × the line width)² of area is tessellation noise, not a designed hole
EDGE_HOLE_MIN_LINES = 0.5


def _decide_edges(shapes: list[_Shape], cfg: _PassCfg) -> None:
    """Set `edge` on the sections of one layer once their kinds are known: a fill-capable section ("fill", "thick")
    takes its body's placement (`_body_edges`, decided over the body's whole height — v1.5 E1), any other "contour"
    (unused by its paths)."""
    for s in shapes:
        s.edge = s.body_edge if s.kind in ("fill", "thick") else "contour"


def _bodies(per_layer: list[tuple[int, list[_Shape]]]) -> list[list[tuple[int, int]]]:
    """v1.5 E1: the connected 3D bodies of the sections, as `optimize.skeleton.section_bodies` joins them — sections on
    neighbouring layers that overlap (an intersection of positive area) are one body.  Lists of (layer index in
    `per_layer`, section index)."""
    base, n = [], 0
    for _, shapes in per_layer:
        base.append(n)
        n += len(shapes)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for j in range(len(per_layer) - 1):
        lo, hi = per_layer[j][1], per_layer[j + 1][1]
        if not lo or not hi:
            continue
        lo_p = np.array([t.poly for t in lo], dtype=object)
        hi_p = np.array([t.poly for t in hi], dtype=object)
        a, b = shapely.STRtree(lo_p).query(hi_p, predicate="intersects")
        if not len(a):
            continue
        touch = shapely.touches(hi_p[a], lo_p[b])           # touching only: no area in common
        for ia, ib, t in zip(a.tolist(), b.tolist(), touch.tolist()):
            if not t:
                ra, rb = find(base[j + 1] + ia), find(base[j] + ib)
                if ra != rb:
                    parent[ra] = rb
    groups: dict = {}
    for j, (_, shapes) in enumerate(per_layer):
        for i in range(len(shapes)):
            groups.setdefault(find(base[j] + i), []).append((j, i))
    return list(groups.values())


def _body_edges(per_layer: list[tuple[int, list[_Shape]]], cfg: _PassCfg, pad_tol: float) -> dict:
    """v1.5 E1: where each section's outline bead runs, decided PER BODY over its whole height
    (`_bodies`), never per layer — before 1.5 each layer chose on its own (a hole or a close neighbour → inset, else on
    the contour), and the printed wall stepped out and back by half a line between layers (the Benchy's ridges).
    "inset" / "contour" apply to every body.  A section `traced` (stack.meta) is always inset.

    v1.6 D2 (the outer boundary of any print is the outer edge of a line or a printed
    droplet): "auto" insets EVERY body — the bead's outer edge on the model.  1.5's flat-pad exception (the same solid,
    isolated section on every layer kept its outline on the contour for full coverage, so a 4 mm pad printed one line
    wider, and so did a 300 µm cube, a post or a straight wall) is gone; full coverage is ``edge="contour"``,
    the user's explicit choice (*Full coverage*: the print one line wider).  Sets ``body_edge`` on every section;
    returns counts for the notes (none since 1.6; `pad_tol` is kept for the callers)."""
    flat = [s for _, shapes in per_layer for s in shapes]
    for s in flat:
        s.body_edge = "inset" if (s.traced or cfg.edge != "contour") else "contour"
    return {}


def _layer_pass(k: int, shapes: list[_Shape], dropped_subtrace: int, by_k: dict[int, list[_Shape]],
                z_of_k: dict[int, float], cfg: _PassCfg, skip: frozenset = frozenset()
                ) -> tuple[list[PathFeature], list[Flag], dict, list, dict]:
    """Everything classify does to ONE layer after the strut / column passes: width class, leaning-ring
    test (reads the shapes of layers k ± TILT_HALO through `by_k`), paths, SKELETON flags, the LAYER INFO
    flag, counts, near misses.  Pure function of its arguments — the serial loop and the worker chunks
    (`classify_chunk`) both call it, so their results are identical.

    v0.4 (S3): sections in `skip` (near-identical to an earlier layer's section, `_reuse_map`) get their kind
    decided but no paths; the parent copies the earlier layer's paths (`_apply_reuse`).  The last element of
    the result is {i: (kind key, paths, generation flags, count deltas, kind, tilt)} for every non-strut section
    (kind and tilt travel with the result: in a worker chunk the parent's shapes are not updated)."""
    from ..workmeter import count_geoms
    count_geoms("layer_pass_vertices", (s.poly for s in shapes))   # the optimizer's work meter (else a no-op)
    pmax = cfg.pmax
    d = cfg.d
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    near_miss: list[tuple[int, float]] = []
    paths: list[PathFeature] = []
    flags: list[Flag] = []
    per: dict = {}
    n = {"pillar": 0, "wall": 0, "thick": 0, "fill": 0}
    for i, s in enumerate(shapes):
        if s.kind != "pillar":
            s.kind = _width_kind(s, d if cfg.dep is None else cfg.dep, cfg.thick_walls)
            if s.kind in ("thick", "fill") and cfg.tilt_correction:
                s.tilt = _tilt_ring(s, k, by_k, z_of_k, d, cfg.lw, dep=cfg.dep)
                if s.tilt is not None:
                    s.kind = "wall"
            if s.kind == "thick" and _is_ring_wall(s, cfg.lw):      # v0.4.1: one ring, not concentric loops
                s.kind = "wall"
            if (s.core_traced or s.traced) and s.kind == "wall" and s.tilt is None:
                s.kind = "fill"                     # v1.6 D1: a traced compact post prints outline + fill, solid
            elif (s.drop_jut and s.kind == "wall" and s.tilt is None and cfg.lw
                  and not is_thinner_than(s.poly, cfg.lw)):
                # v1.6 fix 1: a compact bit taken off its drop, wider than one line, prints as a solid post does
                # (outline half a line in + fill); one under a line keeps its one centred trace
                s.kind = "fill"
            if s.aspect_true <= PILLAR_MAX_ASPECT and s.d_true > pmax and s.kind != "wall":
                counts["compact_over_pillar_max_all"] += 1
                if s.near_miss:          # v1.6 D1: only what a higher --pillar-max prints as one Arc (was ≤ 2·pmax)
                    counts["compact_over_pillar_max"] += 1
                    near_miss.append((k, s.d_true))
        n[s.kind] += 1
    _decide_edges(shapes, cfg)                                       # v0.8: after every kind on the layer is known
    for i, s in enumerate(shapes):
        if s.kind == "pillar":
            continue
        if i in skip:
            per[i] = (_kind_key(s), None, None, None, s.kind, s.tilt)
            continue
        feats, gflags, dc = _poly_paths(s, k, i, cfg)
        per[i] = (_kind_key(s), feats, gflags, dc, s.kind, s.tilt)
        paths.extend(feats)
        flags.extend(gflags)
        for key, v in dc.items():
            counts[key] += v
    counts["pillar"] += n["pillar"]
    counts["wall"] += n["wall"]
    counts["thick_wall"] += n["thick"]
    counts["fill"] += n["fill"]
    if shapes or dropped_subtrace:
        flags.append(Flag(Severity.INFO, "LAYER", f"k={k}: {n['pillar']} strut/pillar, {n['wall']} wall, "
                          f"{n['thick']} thick wall, {n['fill']} fill, {dropped_subtrace} sub-trace dropped",
                          k=k))
    return paths, flags, counts, near_miss, per


def classify_chunk(ks: list[int], by_k: dict[int, list[_Shape]], dropped: dict[int, int],
                   z_of_k: dict[int, float], cfg: _PassCfg, skips: Optional[dict] = None, stop=None) -> list[tuple]:
    """Worker entry point (top-level, spawn-safe): `_layer_pass` for the layers `ks`; `by_k` holds their
    shapes plus TILT_HALO layers either side.  Returns one result per layer done (fewer when `stop()`)."""
    out = []
    skips = skips or {}
    for k in ks:
        if stop is not None and stop():
            break
        out.append(_layer_pass(k, by_k.get(k, []), dropped.get(k, 0), by_k, z_of_k, cfg,
                               skips.get(k, frozenset())))
    return out


def _run_layer_passes(layers: list[SliceLayer], per_layer: list[tuple[int, list[_Shape]]],
                      by_k: dict[int, list[_Shape]], z_of_k: dict[int, float], cfg: _PassCfg,
                      on_layer=None, pool=None, skips: Optional[dict] = None) -> list[tuple]:
    """`_layer_pass` for every layer, in layer order: serially, or — once `parallel.should_go_parallel`
    says so — the remaining layers in chunks on `pool` (a `parallel.LazyPool`).
    ``on_layer(done, total, k, polygons)`` after every layer (serial) / finished chunk (parallel)."""
    from .parallel import run_adaptive
    n = len(per_layer)
    skips = skips or {}

    def serial_one(i: int):
        k, shapes = per_layer[i]
        if reuse.active() is not None:      # the pass reads layers k ± TILT_HALO only (as a worker chunk gets them)
            near = range(k - TILT_HALO, k + TILT_HALO + 1)
            return reuse.call("classify: layer pass", _layer_pass, k, shapes, layers[i].dropped_subtrace,
                              {j: by_k[j] for j in near if j in by_k}, {j: z_of_k[j] for j in near if j in z_of_k},
                              cfg, skips.get(k, frozenset()))
        return _layer_pass(k, shapes, layers[i].dropped_subtrace, by_k, z_of_k, cfg, skips.get(k, frozenset()))

    def make_task(a: int, b: int) -> tuple:
        ks = [k for k, _ in per_layer[a:b]]
        lo, hi = ks[0] - TILT_HALO, ks[-1] + TILT_HALO
        near = [k for k in range(lo, hi + 1) if k in by_k] if hi - lo < 4 * len(ks) + 64 else \
            [k for k in by_k if lo <= k <= hi]
        return ("ajslice.slicer.classify.classify_chunk",
                (ks, {k: by_k[k] for k in near}, {L.k: L.dropped_subtrace for L in layers[a:b]},
                 {k: z_of_k[k] for k in near if k in z_of_k}, cfg, {k: skips[k] for k in ks if k in skips}))

    def on_done(done: int, i: int) -> None:
        if on_layer is not None:
            on_layer(done, n, per_layer[i][0], layers[i].polygons)

    return run_adaptive(n, serial_one, make_task, pool, "classify", on_done)


# --------------------------------------------------------------------------- #
# v0.4 (S3): stable centrelines — a section near-identical to the one below reuses its paths
# --------------------------------------------------------------------------- #
SAME_SECTION_TOL_MM = 1e-5   # [ASSUMED] 0.01 µm: max vertex-to-outline deviation AND mean deviation
                             # (symmetric-difference area / perimeter) for "the same section"; compared with
                             # the section the paths were computed from, so reuse never drifts further than this


def _same_shape(a: _Shape, b: _Shape, tol: float) -> bool:
    """True when two sections are the same shape within `tol` (mm): bounds, area and centroid first (cheap),
    then the symmetric-difference area ≤ tol × perimeter and every vertex of each within tol of the other's
    outline (v0.4, ours)."""
    pa, pb = a.poly, b.poly
    if len(pa.interiors) != len(pb.interiors):
        return False
    # v1.0 fast path: identical sections — an optimizer stack repeats the same polygon layer after layer, and
    # the full check below costs minutes on a lattice with hundreds of holes; the full check answers True for these too
    if pa is pb or pa.equals_exact(pb, 1e-9):
        return True
    per = max(pa.length, pb.length)
    if abs(pa.area - pb.area) > tol * per or abs(a.cx - b.cx) > tol or abs(a.cy - b.cy) > tol:
        return False
    if max(abs(u - v) for u, v in zip(pa.bounds, pb.bounds)) > tol:
        return False
    if pa.symmetric_difference(pb).area > tol * per:
        return False
    for x, y in ((pa, pb), (pb, pa)):
        v = shapely.get_coordinates(x.boundary)
        if len(v) and float(_boundary_clearance(y)(v).max()) > tol:
            return False
    return True


def _reuse_map(per_layer: list[tuple[int, list[_Shape]]], tol: float = SAME_SECTION_TOL_MM
               ) -> tuple[dict[int, dict[int, tuple[int, int]]], dict[int, frozenset]]:
    """{k: {i: (k_root, i_root)}} for every non-strut section near-identical to a section of the previous
    layer whose paths come from (k_root, i_root) — the run's FIRST section, so a slowly changing shape is
    recomputed as soon as it drifts by more than `tol` from the paths' source (S3, ours).  Also the `skip`
    sets for `_layer_pass`.  Deterministic: a pure function of the sections (serial == parallel)."""
    reuse: dict[int, dict[int, tuple[int, int]]] = {}
    root: dict[tuple[int, int], tuple[int, int]] = {}
    shapes_of = dict(per_layer)
    prev_k, prev = None, []
    for k, shapes in per_layer:
        if prev_k is not None and prev_k == k - 1 and prev and shapes:
            cxy = np.array([(t.cx, t.cy) for t in prev])
            tree = cKDTree(cxy) if len(prev) > 64 else None
            for i, s in enumerate(shapes):
                if s.kind == "pillar":
                    continue
                if tree is not None:
                    near = sorted(tree.query_ball_point((s.cx, s.cy), r=tol))
                else:
                    near = np.nonzero(np.hypot(cxy[:, 0] - s.cx, cxy[:, 1] - s.cy) <= tol)[0]
                for j in near:
                    t = prev[int(j)]
                    if t.kind == "pillar":
                        continue
                    rk, ri = root.get((k - 1, int(j)), (k - 1, int(j)))
                    src = shapes_of[rk][ri]
                    if _same_shape(s, src, tol):
                        reuse.setdefault(k, {})[i] = (rk, ri)
                        root[(k, i)] = (rk, ri)
                        break
        prev_k, prev = k, shapes
    skips = {k: frozenset(m) for k, m in reuse.items()}
    return reuse, skips


_ID_RE = None


def _retarget(f: PathFeature, k: int, i: int) -> PathFeature:
    """A copy of path `f` on layer k as section i (id prefix "<letter><k>_<i>" rewritten)."""
    import re
    global _ID_RE
    if _ID_RE is None:
        _ID_RE = re.compile(r"^([A-Z])(\d+)_(\d+)")
    pid = _ID_RE.sub(lambda m: f"{m.group(1)}{k}_{i}", f.id, count=1)
    return PathFeature(k=k, kind=f.kind, vertices=list(f.vertices), bulges=list(f.bulges), closed=f.closed,
                       layer_name=f.layer_name, id=pid)


def _apply_reuse(results: list[tuple], per_layer: list[tuple[int, list[_Shape]]], reuse: dict,
                 cfg: _PassCfg) -> tuple[list[tuple], int]:
    """Fill in the skipped sections: the root section's paths (same vertices, this layer's k and id) when the
    kind matches, else paths computed here.  Returns the completed per-layer results and the reuse count."""
    idx = {k: n for n, (k, _) in enumerate(per_layer)}
    n_reused = 0
    out = list(results)
    for n, (k, shapes) in enumerate(per_layer):
        m = reuse.get(k)
        if not m:
            continue
        paths, flags, counts, near_miss, per = out[n]
        paths, flags, counts, per = list(paths), list(flags), dict(counts), dict(per)
        layer_flag = [f for f in flags if f.code == "LAYER"]
        flags = [f for f in flags if f.code != "LAYER"]
        for i in sorted(m):
            rk, ri = m[i]
            key, _, _, _, kind, tilt = per[i]
            rkey, rfeats, rflags, rdc = out[idx[rk]][4][ri][:4]
            if rfeats is not None and rkey == key:
                feats = [_retarget(f, k, i) for f in rfeats]
                gflags = [Flag(g.severity, g.code, g.message.replace(f"k={rk}:", f"k={k}:", 1), k=k,
                               xy_mm=(shapes[i].cx, shapes[i].cy)) for g in rflags]
                dc = rdc
                n_reused += 1
            else:                                  # the kind differs from the source's: compute this one
                shapes[i].kind, shapes[i].tilt = kind, tilt
                shapes[i].edge = key[2] if len(key) > 2 else "contour"   # v0.8 (decided in the layer pass)
                feats, gflags, dc = _poly_paths(shapes[i], k, i, cfg)
            per[i] = (key, feats, gflags, dc, kind, tilt)
            paths.extend(feats)
            flags.extend(gflags)
            for kk, v in dc.items():
                counts[kk] += v
        # keep the per-layer path order of a pass without skips: by section index, then as generated
        order = {id(f): (j, q) for j, v in sorted(per.items()) for q, f in enumerate(v[1] or [])}
        paths.sort(key=lambda f: order.get(id(f), (10 ** 9, 0)))
        out[n] = (paths, flags + layer_flag, counts, near_miss, per)
    return out, n_reused


def _attach_keep_open(per_layer: list[tuple[int, list[_Shape]]], keep_open, lw: float) -> None:
    """v1.5 E1: ``s.keep`` = the kept-open space within one line of each non-strut section (outside the section itself),
    from `stack.meta["keep_open"]` (a list indexed by k, or {k: geometry}); None where there is none."""
    def at(k: int):
        try:
            return keep_open.get(k) if isinstance(keep_open, dict) else (keep_open[k] if 0 <= k < len(keep_open)
                                                                            else None)
        except (TypeError, IndexError, KeyError):
            return None
    tiny = (EDGE_SLIVER_LINES * lw) ** 2
    for k, shapes in per_layer:
        poll()                                               # a stop point per layer (the user's stop only)
        g = at(k)
        if g is None or getattr(g, "is_empty", True) or not shapes:
            continue
        shapely.prepare(g)
        for s in shapes:
            if s.kind == "pillar":
                continue
            x0, y0, x1, y1 = s.poly.bounds
            if not g.intersects(shapely.box(x0 - lw, y0 - lw, x1 + lw, y1 + lw)):
                continue
            free = g.intersection(s.poly.buffer(lw, quad_segs=8)).difference(s.poly)
            parts = [p for p in shapely.get_parts(free) if p.geom_type == "Polygon" and p.area > tiny]
            if parts:
                s.keep = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def classify(layers: list[SliceLayer], profile: ProcessProfile, *, overlap: float = 0.5,
             fill_style: str = "auto", edge: str = "contour", thick_walls: str = "concentric",
             tilt_correction: bool = True, on_layer=None, pool=None, on_prep=None,
             reuse_paths: bool = True, wide_walls: Optional[str] = None, keep_open=None,
             traced: Optional[list] = None, no_strut=None) -> ClassifyResult:
    """Classify every slice polygon and build Columns / PathFeatures.

    fill_style: "auto" (spiral for near-circular, else raster), "raster",
    "spiral" (raster fallback), "none" (outline only).
    thick_walls: "concentric" (default, 2–4 droplets wide elongated sections → chained rings) or
    "fill" (v0.1: outline + raster).  tilt_correction=False reproduces the v0.1 vertical-only
    pillar test (no strut un-tilting).
    v0.3: ``on_layer(done, total, k, polygons)`` progress hook of the per-layer pass and ``on_prep(what, done,
    total, k, span)`` of the cross-layer preparation (contour measures, strut un-tilting; `PREP_SPAN`) — both
    may raise `progress.Cancelled`; ``pool`` = a `slicer.parallel.LazyPool` for the per-layer pass
    (identical result).
    v0.4 (S3): ``reuse_paths`` (default) — a section the same as the one below within SAME_SECTION_TOL_MM
    (0.01 µm) gets the SAME paths (the run's first section's, translated in z only); identical sections →
    identical routing, and prismatic parts classify once per run (`counts["reused_sections"]`).
    ``wide_walls``: "centreline" (SPEC A.2, default `WIDE_WALLS_DEFAULT`) or "loops" (walls wider than one bead →
    inset loops + the centreline pieces they miss; see `WIDE_WALLS_DEFAULT`).
    v1.5 E1: ``edge`` is decided per body over its whole height (`_body_edges`); ``keep_open`` = one geometry per layer
    (a list indexed by the layer's k, or {k: geometry}; `stack.meta["keep_open"]`): an outline next to that space
    always gets its bead inside the material (`edge_outline`).  ``traced`` = `stack.meta["traced"]` (`_is_traced`).
    v1.6: the strut rule of `_classify_struts` (the drop lands on the section and covers it, D1's width limit,
    D1's Arc radius `strut_arc_radius_mm`); ``no_strut`` = `stack.meta["no_strut"]` (per layer k a list of polygons,
    mm; a list indexed by k or {k: …}): a section whose centroid lies in one is never a strut — a wall / fill (the
    supports).  D2: ``edge="auto"`` insets every body (`_body_edges`); D3: thick-wall rings from half a line in.
    """
    wide_walls = WIDE_WALLS_DEFAULT if wide_walls is None else wide_walls
    if fill_style not in ("auto", "raster", "spiral", "none"):
        raise ValueError(f"unknown fill_style {fill_style!r}")
    if edge not in EDGE_MODES:
        raise ValueError(f"edge must be one of {EDGE_MODES} (got {edge!r})")
    if thick_walls not in ("concentric", "fill"):
        raise ValueError(f"unknown thick_walls {thick_walls!r}")
    d = profile.droplet_mm
    pmax = profile.pillar_max_diam_mm
    pitch = max(d * (1.0 - overlap), 1e-4)
    # path simplification: droplet/4 (v0.1), but never coarser than a quarter of the per-layer step
    # limit dz/tan(crit) — otherwise the simplification alone creates layer-to-layer steps (R2)
    tol = simplify_tolerance_mm(profile)
    ring_tol = ring_tolerance_mm(profile)
    z_of_k = {L.k: L.z_mm for L in layers}
    per_layer = []
    for i, L in enumerate(layers):
        per_layer.append((L.k, [_measure(p) for p in L.polygons]))
        if on_prep is not None:
            on_prep("measuring contours, layer", i + 1, len(layers), L.k, PREP_SPAN[0])
    by_k = dict(per_layer)
    strut_counts = _classify_struts(per_layer, profile, z_of_k, tilt_correction, on_prep=on_prep, traced=traced,
                                    no_strut=no_strut)
    columns, widths = _build_columns(per_layer, profile, z_of_k)
    n_jut = 0
    for _ in range(DROP_JUT_ROUNDS):            # v1.6 fix 1: such drops print traced; the columns are rebuilt
        jut = _drops_jutting(per_layer, columns, profile, z_of_k)
        if not jut:
            break
        for s in jut:
            s.kind = ""
            s.drop_jut = True
        n_jut += len(jut)
        columns, widths = _build_columns(per_layer, profile, z_of_k)
    strut_counts["strut_drop_jut"] = n_jut
    if wide_walls not in ("centreline", "loops"):
        raise ValueError(f"unknown wide_walls {wide_walls!r}")
    lw = float(profile.line_width_mm)
    edge_gap = float(profile.clearance_at_mm(max(1, len(layers)))) + lw
    dep = deposit_mm(profile)                   # the wall rule's deposit size (= d unless deposit from bead width)
    cfg = _PassCfg(d, pmax, pitch, tol, ring_tol, fill_style, thick_walls, tilt_correction, wide_walls, lw,
                   edge, edge_gap, None if dep == d else dep)
    if keep_open is not None:
        _attach_keep_open(per_layer, keep_open, lw)
    body_counts = _body_edges(per_layer, cfg, max(SAME_SECTION_TOL_MM, tol))
    paths: list[PathFeature] = []
    flags: list[Flag] = []
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    near_miss: list[tuple[int, float]] = []
    reuse, skips = _reuse_map(per_layer) if reuse_paths else ({}, {})
    results = _run_layer_passes(layers, per_layer, by_k, z_of_k, cfg, on_layer=on_layer, pool=pool, skips=skips)
    results, n_reused = _apply_reuse(results, per_layer, reuse, cfg)
    narrow_ks: list[int] = []
    for (k, _), (lp, lf, lc, ln, _) in zip(per_layer, results):
        paths.extend(lp)
        flags.extend(lf)
        for key, v in lc.items():
            counts[key] += v
        near_miss.extend(ln)
        if lc.get("narrow_wall"):
            narrow_ks.append(k)
    for c in columns:
        w = widths.get(c.id, 0.0)
        if w > STRUT_WIDER_TOL * d:
            counts["struts_wider_than_droplet"] += 1
        printed = 2.0 * printed_arc_radius_for(profile, c.radius_mm)   # v1.6: the drop model (was 2·ArcR)
        if c.radii:
            continue        # v1.6: a drop size per layer prints each layer to its own section (D1)
        if w > STRUT_WIDER_TOL * printed or w < printed / STRUT_WIDER_TOL:
            why = ("capped at 3 x droplet/2" if w > printed else
                   "narrower than one line: it prints one line wide, centred (D1)")
            flags.append(Flag(Severity.INFO, "STRUT_WIDTH",
                              f"{c.id}: modelled width {w*1000:.0f} µm, printed ArcR {c.radius_mm*1000:.1f} µm "
                              f"(~{printed*1000:.0f} µm) — {why} [ASSUMED]",
                              k=c.k_start, xy_mm=c.base_xy, feature_id=c.id))
    if narrow_ks:                       # v1.6 (rules card 2026-11-10): narrower than one line → one line, said
        flags.append(Flag(Severity.INFO, NARROW_CODE,
                          f"{counts['narrow_wall']:,} wall section(s) on {len(narrow_ks):,} layer(s) "
                          f"(k = {narrow_ks[0]}" + (f"–{narrow_ks[-1]}" if narrow_ks[-1] != narrow_ks[0] else "")
                          + f") are narrower than one line ({lw * 1000:g} µm): each "
                          "prints one line wide, centred on its middle, so the print is wider than the model there "
                          "[ASSUMED line width]"))
    flags.extend(_strut_drop_flags(per_layer, columns, profile))     # v1.1: WARN only — the drops are unchanged
    flags.insert(0, Flag(Severity.INFO, "CLASSIFY",
                         f"{len(columns)} column(s) from {counts['pillar']} strut/pillar sections; "
                         f"{counts['wall']} wall sections ({counts['leaning_ring_wall']} leaning ring(s)) -> "
                         f"{counts['wall_paths']} path(s); "
                         f"{counts['thick_wall']} thick-wall sections -> {counts['thick_wall_paths']} path(s); "
                         f"{counts['fill']} fill sections -> {counts['outline_paths']} outline(s) + "
                         f"{counts['fill_paths']} fill path(s)"))
    log.info(flags[0].message)
    counts["reused_sections"] = n_reused
    counts.update({f"edge_{key}": v for key, v in body_counts.items()})
    counts.update(strut_counts)                 # v1.6: strut_off_material, strut_traced, strut_low_cover, no_strut
    return ClassifyResult(columns, paths, flags, counts, widths, near_miss)
