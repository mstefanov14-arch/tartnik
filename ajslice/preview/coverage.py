"""
ajslice.preview.coverage — what a layer actually DEPOSITS vs what it is meant to cover (v1.0; FROZEN SIGNATURES,
2026-10-31). Used by the print playback (GUI), the FILL_GAP check, the pad /
wavy-wall generators (dense pads — a battery pad ends up a fully dense 2D circle) and the
optimizer's metrics.

Model (ours, [ASSUMED] where the preset is): a path deposits a bead of the PRINTED width at that height
(`ProcessProfile.line_width_at_um(n)`, n = layers printed at that spot so far, ≥ 1) centred on its centre line (bulge
arcs sampled ≤ 2 µm chord error); a pillar drop deposits a disc of radius stroke / 2 + ArcR − droplet / 2 (v1.5 E2: the slicer's own
model, `model.printed_arc_radius_mm` — before 1.5 a disc of ArcR); a repeated pass deposits again (counted
in `overlap`). Travel deposits nothing. Units: mm in geometry, µm in the numbers meant for text.

Implementation notes (B2, ours):
* n (the layers printed at a spot so far): a SLICED plan (it has slice layers) uses the layer index, n = k + 1; a plan
  built directly (generators, coupon) counts the layers on which the SAME path (same vertices) was printed up to and
  including k — a coupon wall at k has n = k + 1, a pad of 8 passes has n = 1 … 8 on its passes. A copy pass p (the
  .lsp's `passes`, printed after all layers) adds p × the feature's layer count.
* print order: `lisp.order.layer_entities` exactly as `lisp.emit` calls it (the plan's order, the head position carried
  over from the layers below, reversed / rotated paths, growth repeats, extra and left-out drops). Copy passes are
  listed after the layer's own features (in the .lsp they run after ALL layers; the copies keep the drawing order —
  [VERIFY in AutoCAD / VMTools]).
* overlap (double deposition): each bead is split into pieces (≤ CHUNK_TURN_DEG of turning and ≤ CHUNK_LEN_BEADS bead
  widths long); a piece overlapping an earlier piece counts, except where two consecutive pieces of one bead meet (the
  joint disc). A bead's overlap with itself inside one piece (a bend tighter than half a bead) is not counted.
* A check of the model (a measurement of the D4 image (ours), 2026-10-31): the 300-NMC D4 coupon pad
  (4 layers, 100 µm per turn) shows gap bands of ~25 µm FWHM, about 79 % as dark as the pad (overspray partly covers
  them); D8 / D16 look closed. This model with the log-linear width table gives a bead of ~85 µm at 4 layers → a 15 µm
  gap (the image implies a 65–75 µm bead), and ~0.6 µm at 8 layers (closed). The table's interpolation between 1 and 10
  layers is the weak point [VERIFY with the coupon v1.0 pitch row].
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..model import printed_arc_radius_mm

#: a gap smaller than (L/4)² is not reported (sub-resolution sliver), L = the printed line width
GAP_MIN_FRAC_OF_L = 0.25

# ---- implementation constants (ours, [ASSUMED]) ------------------------------------------------------------------- #
#: chord error of the sampled bulge arcs (the frozen model: ≤ 2 µm)
CHORD_TOL_MM = 0.002
#: round caps / joins of the bead buffer: segments per quarter circle (≤ 0.6 µm error at a 56 µm bead)
QUAD_SEGS = 4
#: overlap pieces: at most this much turning and this many bead widths long
CHUNK_TURN_DEG = 90.0
CHUNK_LEN_BEADS = 24.0
#: largest-gap search tolerance (mm) for shapely.maximum_inscribed_circle
MIC_TOL_MM = 0.0005
#: a layer counts as dense when coverage ≥ 1 − this and no gap is left after the sliver filter
DENSE_TOL = 1e-4


@dataclass
class Stroke:
    """One printed feature in deposition order, for the playback (constant on-screen speed —
    "keep the speed a uniform constant, its not a physics simulation")."""
    index: int                       # order within the layer (0 = first printed)
    kind: str                        # "path" | "drop" | "travel"
    feature_id: str                  # PathFeature.id / Column.id ("" for travel)
    points: Any                      # (N, 2) float array, mm — the centre line (densified), or [centre] for a drop
    width_mm: float                  # bead width (path) or printed drop diameter (drop: 2 (stroke / 2 + ArcR − droplet / 2)); 0 travel
    length_mm: float                 # along the centre line (travel: straight-line distance)


@dataclass
class LayerCoverage:
    k: int
    design: Any                      # shapely geometry the layer should cover (plan.design[k] or the slice section)
    deposited: Any                   # union of bead footprints
    gaps: Any                        # design − deposited, slivers below (GAP_MIN_FRAC_OF_L · L)² dropped
    spill: Any                       # deposited − design (material outside the design)
    overlap: Any                     # deposited twice or more on this layer
    coverage: float                  # area(design ∩ deposited) / area(design), 0..1 (1.0 when design is empty)
    largest_gap_um: float            # max inscribed diameter over the gaps, µm (0 when none)
    gap_area_um2: float
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _empty():
    from shapely.geometry import GeometryCollection
    return GeometryCollection()


def bulge_polyline(vertices, bulges, closed: bool = False, tol_mm: float = CHORD_TOL_MM) -> np.ndarray:
    """The centre line of an LWPOLYLINE (vertices + AutoCAD bulges, tan(θ/4), + = counter-clockwise) as an (N, 2)
    array, every bulge arc sampled with a chord error ≤ `tol_mm`; a closed path ends on its first vertex again."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 2)
    n = len(v)
    if n == 0:
        return np.zeros((0, 2))
    if n == 1:
        return v.copy()
    b = np.zeros(n)
    bl = np.asarray(list(bulges)[:n], dtype=float)
    b[:len(bl)] = bl
    if closed:
        p0, p1, bb = v, np.roll(v, -1, axis=0), b
    else:
        p0, p1, bb = v[:-1], v[1:], b[:-1]
    d = p1 - p0
    c = np.hypot(d[:, 0], d[:, 1])
    arc = (np.abs(bb) > 1e-12) & (c > 1e-12)
    if not arc.any():
        # no arc to sample: the centre line is the vertices (and the first again when closed) — exactly what the
        # general route below returns then (one point per segment, its start vertex), without its arithmetic
        return np.vstack([p0, p1[-1:] if not closed else v[:1]])
    theta = 4.0 * np.arctan(bb)                                  # signed included angle
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(arc, c / (2.0 * np.abs(np.sin(theta / 2.0))), 0.0)
        ratio = np.clip(1.0 - tol_mm / np.where(R > 0, R, 1.0), -1.0, 1.0)
        step = 2.0 * np.arccos(ratio)                             # largest sub-angle within the chord error
        nsub = np.where(arc & (R > tol_mm), np.ceil(np.abs(theta) / np.maximum(step, 1e-9)), 1.0)
    nsub = np.maximum(1, nsub.astype(np.int64))
    # centre: midpoint + h * left normal, h = c (1 - b²) / (4 b)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(arc, c * (1.0 - bb * bb) / (4.0 * np.where(arc, bb, 1.0)), 0.0)
        nx = np.where(c > 0, -d[:, 1] / np.where(c > 0, c, 1.0), 0.0)
        ny = np.where(c > 0, d[:, 0] / np.where(c > 0, c, 1.0), 0.0)
    cx = (p0[:, 0] + p1[:, 0]) / 2.0 + h * nx
    cy = (p0[:, 1] + p1[:, 1]) / 2.0 + h * ny
    a0 = np.arctan2(p0[:, 1] - cy, p0[:, 0] - cx)
    seg = np.repeat(np.arange(len(p0)), nsub)                    # one row per emitted point (segment start incl.)
    first = np.concatenate([[0], np.cumsum(nsub)[:-1]])
    j = np.arange(len(seg)) - np.repeat(first, nsub)             # 0 … nsub-1 within its segment
    t = j / np.repeat(nsub, nsub)
    is_arc = arc[seg]
    ang = a0[seg] + theta[seg] * t
    px = np.where(is_arc, cx[seg] + R[seg] * np.cos(ang), p0[seg, 0] + d[seg, 0] * t)
    py = np.where(is_arc, cy[seg] + R[seg] * np.sin(ang), p0[seg, 1] + d[seg, 1] * t)
    pts = np.column_stack([px, py])
    pts[first] = p0                                               # segment starts exactly on the vertices
    end = p1[-1:] if not closed else v[:1]
    return np.vstack([pts, end])


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _bead(pts: np.ndarray, width_mm: float, quad_segs: Optional[int] = None):
    """Footprint of a bead of `width_mm` on the centre line `pts` (round caps and joins of `quad_segs` segments per
    quarter circle; None: QUAD_SEGS, the deposit model's)."""
    import shapely
    from shapely.geometry import LineString, Point
    q = QUAD_SEGS if quad_segs is None else int(quad_segs)
    if width_mm <= 0 or len(pts) == 0:
        return _empty()
    if len(pts) == 1 or _polyline_length(pts) < 1e-12:
        return Point(float(pts[0, 0]), float(pts[0, 1])).buffer(width_mm / 2.0, quad_segs=q)
    return shapely.buffer(LineString(pts), width_mm / 2.0, quad_segs=q)


def _chunks(pts: np.ndarray, width_mm: float) -> list[np.ndarray]:
    """Split a centre line into pieces of ≤ CHUNK_TURN_DEG turning and ≤ CHUNK_LEN_BEADS bead widths (shared end
    points) — the unit of the overlap test."""
    n = len(pts)
    if n < 3:
        return [pts]
    d = np.diff(pts, axis=0)
    seglen = np.hypot(d[:, 0], d[:, 1])
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)   # turning at interior vertices 1 … n-2
    max_turn = math.radians(CHUNK_TURN_DEG)
    max_len = max(CHUNK_LEN_BEADS * width_mm, 1e-6)
    out, i0, acc_t, acc_l = [], 0, 0.0, 0.0
    for i in range(1, n - 1):
        acc_l += seglen[i - 1]
        acc_t += turn[i - 1]
        if acc_t > max_turn or acc_l > max_len:
            out.append(pts[i0:i + 1])
            i0, acc_t, acc_l = i, 0.0, 0.0
    out.append(pts[i0:])
    return out


# --------------------------------------------------------------------------- #
# widths
# --------------------------------------------------------------------------- #
def bead_width_mm(profile: Any, n_layers: int = 1) -> float:
    """Printed width of one trace after `n_layers` stacked passes (mm) — the preset's width table, else line_width_um."""
    return float(profile.line_width_at_um(max(1, int(n_layers)))) / 1000.0


# --------------------------------------------------------------------------- #
# per-plan cache
# --------------------------------------------------------------------------- #
def _fingerprint(plan: Any) -> tuple:
    p = plan.profile
    return (id(plan.paths), len(plan.paths), id(plan.columns), len(plan.columns), int(max(1, plan.passes)),
            getattr(plan, "order", "rows") or "rows", len(plan.layers), id(getattr(plan, "design", None)),
            len(getattr(plan, "design", {}) or {}), tuple(p.width_table()), float(p.line_width_mm),
            float(p.arc_rotation_deg), float(p.arc_sweep_deg), float(p.arc_diameter_um))


def _cache(plan: Any) -> dict:
    fp = _fingerprint(plan)
    c = plan.__dict__.get("_coverage_cache")
    if c is None or c.get("fp") != fp:
        c = {"fp": fp, "pos": [], "seq": {}, "fps": {}, "cov": {}, "dep": {}}
        plan.__dict__["_coverage_cache"] = c
    return c


def _paths_by_k(plan: Any, c: dict) -> dict:
    if "by_k" not in c:
        by: dict = {}
        for pf in plan.paths:
            by.setdefault(pf.k, []).append(pf)
        c["by_k"] = by
    return c["by_k"]


def _path_key(pf: Any) -> tuple:
    return (bool(pf.closed), np.round(np.asarray(pf.vertices, dtype=float), 7).tobytes())


def _families(plan: Any, c: dict) -> dict:
    """Generator plans: path id → (its layer's place in its stack, 1-based; the stack's layer count) — a stack = the
    layers on which the same path geometry is printed."""
    if "fam" not in c:
        fam: dict = {}
        keys = {}
        for pf in plan.paths:
            kk = _path_key(pf)
            keys[id(pf)] = (kk, int(pf.k))
            fam.setdefault(kk, set()).add(int(pf.k))
        fam = {key: sorted(ks) for key, ks in fam.items()}
        c["fam"] = {i: (bisect.bisect_right(fam[kk], k), len(fam[kk])) for i, (kk, k) in keys.items()}
    return c["fam"]


def _head_before(plan: Any, k: int, c: dict) -> tuple:
    """The head position when layer k starts (the emitter's replay from the plan's start corner)."""
    from ..lisp.order import layer_entities, plan_start, tour_cache
    if "start" not in c:
        c["start"] = plan_start(plan)
    start = c["start"]
    pos_list = c["pos"]                           # pos_list[i] = position after layer i
    by_k = _paths_by_k(plan, c)
    order = getattr(plan, "order", "rows") or "rows"
    cache = tour_cache(plan)
    seen = c.setdefault("pos_by_key", {})
    rot = float(plan.profile.arc_rotation_deg)
    while len(pos_list) < k:
        kk = len(pos_list)
        pos = pos_list[-1] if pos_list else start
        lp = by_k.get(kk, [])
        if lp or any(col.center_at(kk) is not None for col in plan.columns):
            # a layer that repeats an earlier one from the same head position ends where it ended (identical layers
            # of a lattice candidate: no tour rebuilt) — the arc start angle (k·rotation) is part of the key
            key = (_geometry_key(plan, kk, c), round(pos[0], 7), round(pos[1], 7),
                   round((kk * rot) % 360.0, 6) if plan.columns else 0.0)
            if key in seen:
                pos = seen[key]
            else:
                _, _, pos = layer_entities(plan, kk, None, order=order, paths=lp, start=start, pos=pos, cache=cache)
                seen[key] = pos
        pos_list.append(pos)
    return pos_list[k - 1] if k > 0 else start


def _n_at(plan: Any, pf: Any, k: int, p: int, c: dict) -> int:
    """Layers printed at this path's spot so far (≥ 1) — see the module notes."""
    if plan.layers:
        return int(k) + 1 + p * int(plan.n_layers)
    idx, n = _families(plan, c).get(id(pf), (1, 1))
    return idx + p * n


def bead_layers(plan: Any, pf: Any, k: Optional[int] = None, memo: Optional[dict] = None) -> int:
    """The stack height under path `pf`'s bead on layer `k` (default: its own layer), copy passes not counted: the
    layers printed at that spot up to and including k (≥ 1) — k + 1 in a sliced plan, the path's place in the stack
    of layers that print the same path in a plan built directly (module notes).  The layer count at which the 2D view,
    the print playback and the electrode metrics read a bead's width (`model.bead_width_at_mm`), as this module's
    beads do: a bead's width never depends on the layers printed after it.  `memo`: a dict that keeps the stacks of
    a plan built directly between calls (default: this module's cache on the plan)."""
    k = int(pf.k if k is None else k)
    if plan.layers:
        return k + 1
    return _n_at(plan, pf, k, 0, _cache(plan) if memo is None else memo)


# --------------------------------------------------------------------------- #
# the sequence
# --------------------------------------------------------------------------- #
def _sequence(plan: Any, k: int) -> list[Stroke]:
    c = _cache(plan)
    if k in c["seq"]:
        return c["seq"][k]
    from ..lisp.order import layer_entities, tour_cache
    by_k = _paths_by_k(plan, c)
    order = getattr(plan, "order", "rows") or "rows"
    pos = _head_before(plan, k, c)
    lp = by_k.get(k, [])
    ents: list = []
    if lp or any(col.center_at(k) is not None for col in plan.columns):
        ents, _, _ = layer_entities(plan, k, None, order=order, paths=lp, start=c["start"], pos=pos,
                                    cache=tour_cache(plan))
    sweep = math.radians(plan.profile.arc_sweep_deg)
    out: list[Stroke] = []
    head = np.asarray(pos, dtype=float)
    passes = max(1, int(plan.passes))
    for p in range(passes):
        for e in ents:
            s = np.asarray(e.start, dtype=float)
            dist = float(np.hypot(*(s - head)))
            out.append(Stroke(len(out), "travel", "", np.vstack([head, s]), 0.0, dist))
            if e.kind == "arc":
                fid = getattr(e.col, "id", "") or ""
                # v1.5 E2: an Arc prints a disc of stroke / 2 + ArcR − droplet / 2 (`model.printed_arc_radius_mm`), as the checks
                out.append(Stroke(len(out), "drop", fid, np.array([[e.cx, e.cy]], dtype=float),
                                  2.0 * printed_arc_radius_mm(e.r, plan.profile.droplet_mm,
                                                              plan.profile.arc_stroke_mm), float(e.r * sweep)))
            else:
                pts = bulge_polyline(e.vertices, e.bulges, e.closed)
                n = _n_at(plan, e.path, k, p, c)
                out.append(Stroke(len(out), "path", getattr(e.path, "id", "") or "", pts,
                                  bead_width_mm(plan.profile, n), _polyline_length(pts)))
            head = np.asarray(e.end, dtype=float)
    c["seq"][k] = out
    return out


def deposition_sequence(plan: Any, k: int, *, include_travel: bool = True) -> list[Stroke]:
    """The layer's features in the order the .lsp prints them (`lisp.order`, honouring plan.order, reversed / rotated
    paths, repeats, extra / left-out drops), with the travel moves between them."""
    seq = _sequence(plan, int(k))
    return list(seq) if include_travel else [s for s in seq if s.kind != "travel"]


# --------------------------------------------------------------------------- #
# footprints
# --------------------------------------------------------------------------- #
def _stroke_fp(plan: Any, k: int, i: int):
    """Footprint of stroke i of layer k (cached; travel → None)."""
    c = _cache(plan)
    fp = c["fps"].setdefault(k, {})
    if i not in fp:
        s = _sequence(plan, k)[i]
        fp[i] = None if (s.kind == "travel" or s.width_mm <= 0) else _bead(s.points, s.width_mm)
    return fp[i]


def _last_pass(plan: Any, k: int) -> list[Stroke]:
    """The strokes of the layer's last copy pass (all of them when passes = 1). Every copy pass re-prints the same
    centre lines at a width that never shrinks (n grows), so the last pass contains the earlier ones."""
    seq = _sequence(plan, k)
    passes = max(1, int(plan.passes))
    per = len(seq) // passes
    return seq[(passes - 1) * per:] if per else []


def _may_fold(pts: np.ndarray, width_mm: float) -> bool:
    """Can a bead overlap itself? Only when its centre line turns more than half a turn (spirals, rasters, hairpins)
    or it is so small that the bead closes on itself (fix round: rings around lattice holes need no pieces)."""
    if len(pts) < 3:
        return False
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    if min(x1 - x0, y1 - y0) < width_mm:
        return True
    d = np.diff(pts, axis=0)
    keep = np.hypot(d[:, 0], d[:, 1]) > 1e-12
    ang = np.arctan2(d[keep, 1], d[keep, 0])
    if len(ang) < 2:
        return False
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi).sum()
    closed = np.allclose(pts[0], pts[-1])
    return turn > (2.2 * np.pi if closed else 1.0 * np.pi)


def _layer_overlap(plan: Any, k: int):
    """Union of the areas of layer k deposited twice or more (cached; see the module notes). Different beads are
    compared whole (an STRtree of their footprints); a bead is cut into pieces only when it can fold onto itself."""
    import shapely
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    c = _cache(plan)
    ov = c.setdefault("ov", {})
    if k in ov:
        return ov[k]
    strokes = [s for s in _last_pass(plan, k) if s.kind != "travel" and s.width_mm > 0]
    fps = [_stroke_fp(plan, k, s.index) for s in strokes]
    out = []
    if len(fps) > 1:                                   # between different beads
        tree = STRtree(fps)
        left, right = tree.query(fps, predicate="intersects")
        for i, j in zip(left.tolist(), right.tolist()):
            if i < j:
                inter = shapely.intersection(fps[i], fps[j])
                if not inter.is_empty and inter.area > 0:
                    out.append(inter)
    for s in strokes:                                  # a bead over itself
        if s.kind != "path" or not _may_fold(s.points, s.width_mm):
            continue
        parts = _chunks(s.points, s.width_mm)
        if len(parts) < 2:
            continue
        pieces = [_bead(q, s.width_mm) for q in parts]
        joints = [None] + [(tuple(q[0]), s.width_mm) for q in parts[1:]]
        g = _overlap(pieces, [0] * len(pieces), joints)
        if not g.is_empty:
            out.append(g)
    g = shapely.union_all(out) if out else _empty()
    passes = max(1, int(plan.passes))
    if passes > 1:                                     # every earlier pass lies under the next one
        seq = _sequence(plan, k)
        per = len(seq) // passes
        prev = [_stroke_fp(plan, k, s.index) for s in seq[(passes - 2) * per:(passes - 1) * per]]
        prev = [q for q in prev if q is not None]
        if prev:
            g = shapely.union_all([g] + prev)
    ov[k] = g
    return g


def _overlap(pieces: list, owner: list, joints: list):
    """Union of the areas where pieces overlap (pieces of one bead: consecutive pieces only count away from their
    shared joint)."""
    import shapely
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    if len(pieces) < 2:
        return _empty()
    tree = STRtree(pieces)
    out = []
    for j, g in enumerate(pieces):
        cand = tree.query(g)
        cand = cand[cand < j]
        for i in cand.tolist():
            inter = shapely.intersection(g, pieces[i])
            if inter.is_empty or inter.area <= 0:
                continue
            if i == j - 1 and owner[i] == owner[j] and joints[j] is not None:
                (jx, jy), w = joints[j]
                inter = inter.difference(Point(jx, jy).buffer(w / 2.0 * 1.02 + 1e-6, quad_segs=8))
                if inter.is_empty or inter.area <= 1e-12:
                    continue
            out.append(inter)
    if not out:
        return _empty()
    return shapely.union_all(out)


def deposited_geometry(plan: Any, k: int, *, upto: Optional[int] = None) -> Any:
    """Union of the bead footprints of layer k (the first `upto` strokes only, when given — the playback's state)."""
    import shapely
    k = int(k)
    seq = _sequence(plan, k)
    n = len(seq) if upto is None else max(0, min(int(upto), len(seq)))
    c = _cache(plan)
    if n == len(seq):                              # the whole layer = its last copy pass (it contains the others)
        full = c.setdefault("full", {})
        if k not in full:
            gs = [_stroke_fp(plan, k, s.index) for s in _last_pass(plan, k)]
            gs = [g for g in gs if g is not None]
            full[k] = shapely.union_all(gs) if gs else _empty()
        return full[k]
    memo = c["dep"].get(k)                         # (n, geometry) of the last call — the playback steps forward
    if memo is not None and memo[0] == n:
        return memo[1]
    if memo is not None and memo[0] < n:
        add = [_stroke_fp(plan, k, i) for i in range(memo[0], n)]
        add = [g for g in add if g is not None]
        g = shapely.union_all([memo[1]] + add) if add else memo[1]
    else:
        gs = [_stroke_fp(plan, k, i) for i in range(n)]
        gs = [q for q in gs if q is not None]
        g = shapely.union_all(gs) if gs else _empty()
    c["dep"][k] = (n, g)
    return g


# --------------------------------------------------------------------------- #
# coverage
# --------------------------------------------------------------------------- #
def layer_design(plan: Any, k: int) -> tuple[Any, str]:
    """(the area layer k is meant to cover, where it came from): plan.design[k], else the union of the slice section
    of layer k, else empty."""
    import shapely
    design = getattr(plan, "design", None) or {}
    if k in design and design[k] is not None:
        return design[k], "plan.design"
    for L in plan.layers:
        if L.k == k:
            polys = [q for q in (L.polygons or []) if q is not None and not q.is_empty]
            return (shapely.union_all(polys) if polys else _empty()), "slice section"
    return _empty(), "none"


def largest_inscribed_diameter_mm(geom: Any, tol_mm: float = MIC_TOL_MM) -> float:
    """Max inscribed circle diameter over the polygons of `geom` (mm), 0 for an empty geometry."""
    import shapely
    polys = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]
    if not polys:
        return 0.0
    # bound each polygon by its area and its bounding box, best first; stop when no bound can beat the best
    cand = []
    for g in polys:
        x0, y0, x1, y1 = g.bounds
        ub = min(2.0 * math.sqrt(g.area / math.pi), x1 - x0, y1 - y0)
        strip = 4.0 * g.area / max(g.length, 1e-18)               # the width of a strip of that area and outline
        cand.append((ub, strip, g))
    cand.sort(key=lambda t: (-t[1], -t[0]))                        # likely widest first, so the bound stops early
    best = 0.0
    for ub, _, g in cand:
        if ub <= best:
            continue
        if best > 0 and g.buffer(-best / 2.0, quad_segs=2).is_empty:
            continue                                               # no disc wider than the best fits in it
        tol = min(0.002, max(tol_mm, 0.02 * ub))                   # ≤ 2 µm, relative on big shapes (speed)
        r = shapely.maximum_inscribed_circle(g, tol).length
        best = max(best, 2.0 * float(r))
    return best


def _drop_slivers(geom: Any, min_area: float):
    import shapely
    if geom.is_empty:
        return _empty()
    keep = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and g.area >= min_area]
    if not keep:
        return _empty()
    return shapely.union_all(keep) if len(keep) > 1 else keep[0]


def gap_geometry(design: Any, deposited: Any, line_width_mm: float, *, raw: Any = None):
    """design − deposited without what the model cannot resolve: parts narrower than its own resolution (the 2 µm
    chord error of the sampled arcs — e.g. the sub-µm bands between two beads that just touch) are opened away, then
    gaps below (GAP_MIN_FRAC_OF_L · L)² are dropped as slivers. `raw` = design − deposited when already known."""
    import shapely
    if raw is None:
        raw = shapely.difference(design, deposited) if not deposited.is_empty else design
    if raw.is_empty:
        return _empty()
    r = CHORD_TOL_MM / 2.0
    opened = raw.buffer(-r, quad_segs=2)
    if opened.is_empty:
        return _empty()
    opened = shapely.intersection(opened.buffer(r, quad_segs=2), raw)
    return _drop_slivers(opened, (GAP_MIN_FRAC_OF_L * line_width_mm) ** 2)


def layer_coverage(plan: Any, k: int, *, design: Any = None) -> LayerCoverage:
    """Coverage of layer k against `design` (default: plan.design[k], else the slice section of layer k)."""
    import shapely
    k = int(k)
    c = _cache(plan)
    if design is None and k in c["cov"]:
        return c["cov"][k]
    notes: list = []
    if design is None:
        design, src = layer_design(plan, k)
    else:
        src = "given"
    notes.append(f"design: {src}")
    # identical layers (a lattice candidate repeats one section over hundreds of layers) are worked once (fix round)
    sig = None
    if src != "given":
        sig = (_layer_signature(plan, k), _geom_signature(design))
        hit = c.setdefault("cov_sig", {}).get(sig)
        if hit is not None:
            import dataclasses
            cov = dataclasses.replace(hit, k=k, notes=list(hit.notes))
            c["cov"][k] = cov
            return cov
    dep = deposited_geometry(plan, k)
    ov = _layer_overlap(plan, k)
    L = plan.profile.line_width_mm
    if design is None or design.is_empty or design.area <= 0:
        cov = LayerCoverage(k, design if design is not None else _empty(), dep, _empty(),
                            dep, ov, 1.0, 0.0, 0.0, notes + ["no design area on this layer"])
    else:
        gaps = gap_geometry(design, dep, L)
        spill = shapely.difference(dep, design) if not dep.is_empty else _empty()
        covered = shapely.intersection(design, dep).area if not dep.is_empty else 0.0
        frac = max(0.0, min(1.0, covered / design.area))
        gmax = largest_inscribed_diameter_mm(gaps) * 1000.0
        cov = LayerCoverage(k, design, dep, gaps, spill, ov, frac, gmax, float(gaps.area) * 1e6, notes)
        if not gaps.is_empty:
            n_g = len(getattr(gaps, "geoms", [gaps]))
            cov.notes.append(f"{n_g} gap(s), largest {gmax:.0f} µm across (ours)")
    if not cov.overlap.is_empty:
        cov.notes.append(f"double deposition {cov.overlap.area * 1e6:,.0f} µm² (ours)")
    if src == "given":
        return cov
    c["cov"][k] = cov
    if sig is not None:
        c["cov_sig"][sig] = cov
    return cov


def _geom_signature(g: Any) -> tuple:
    if g is None or g.is_empty:
        return ("empty",)
    return (round(g.area, 9), tuple(round(v, 5) for v in g.bounds), round(g.length, 6))


def _layer_signature(plan: Any, k: int) -> tuple:
    """What layer k prints, up to float noise: every stroke's kind, width and centre line (rounded to 1 nm)."""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for st in _last_pass(plan, k):
        if st.kind == "travel":
            continue
        h.update(st.kind.encode())
        h.update(np.round(np.asarray([st.width_mm]), 9).tobytes())
        h.update(np.round(np.asarray(st.points, dtype=float), 6).tobytes())
    return (h.hexdigest(), max(1, int(plan.passes)))


def _geometry_key(plan: Any, k: int, c: dict) -> tuple:
    """A cheap key of what layer k draws — the path count, the vertex count and every 16th path's vertices, the drops'
    centres (no widths, no print order): groups the layers of a plan that repeat one section (fix round: a lattice
    candidate has ~1,500 paths per layer)."""
    import hashlib
    keys = c.setdefault("gkey", {})
    if k not in keys:
        h = hashlib.blake2b(digest_size=16)
        lp = _paths_by_k(plan, c).get(k, [])
        h.update(np.asarray([len(lp), sum(len(pf.vertices) for pf in lp)], dtype=np.int64).tobytes())
        for pf in lp[::16]:
            h.update(np.round(np.asarray(pf.vertices, dtype=float), 6).tobytes())
        for col in plan.columns:
            xy = col.center_at(k)
            if xy is not None:
                h.update(np.round(np.asarray(xy, dtype=float), 6).tobytes())
        keys[k] = h.hexdigest()
    return keys[k]


def is_dense(cov: LayerCoverage, tol: float = DENSE_TOL) -> bool:
    """True when the layer covers its whole design: coverage ≥ 1 − tol and no gap left after the sliver filter."""
    return cov.coverage >= 1.0 - tol and (cov.gaps is None or cov.gaps.is_empty)


def _layers_with_design(plan: Any) -> list[int]:
    ks = set(int(k) for k, g in (getattr(plan, "design", None) or {}).items() if g is not None and not g.is_empty)
    for L in plan.layers:
        if any(q is not None and not q.is_empty for q in (L.polygons or [])):
            ks.add(int(L.k))
    return sorted(ks)


def plan_coverage(plan: Any, ks: Optional[Sequence[int]] = None) -> list[LayerCoverage]:
    """layer_coverage for the given layers (default: every layer that has a design / section)."""
    ks = _layers_with_design(plan) if ks is None else [int(k) for k in ks]
    return [layer_coverage(plan, k) for k in ks]


# --------------------------------------------------------------------------- #
# the summary block (wired into SliceResult.summary()["coverage"])
# --------------------------------------------------------------------------- #
#: coverage_summary looks at no more than this many layers: layers that repeat one section are sampled at their
#: first, middle and last layer, the rest evenly (ours; fix round: lattice candidates)
SUMMARY_MAX_LAYERS = 12
COVERAGE_BASIS = ("bead = centre line ± half the printed width at that height (preset width table, n = layers printed "
                  "at that spot), pillar drop = disc of radius stroke / 2 + ArcR − droplet / 2, travel deposits nothing; gaps smaller than (L/4)² "
                  "ignored; uniform deposition, no flow / spreading physics [ASSUMED] (ours)")


def _filled_layers(plan: Any) -> list[int]:
    """Layers that carry a fill (a 'fill' path) or a generator's design area."""
    ks = {int(pf.k) for pf in plan.paths if pf.kind == "fill"}
    ks |= {int(k) for k, g in (getattr(plan, "design", None) or {}).items() if g is not None and not g.is_empty}
    return sorted(ks)


def _filled_area(plan: Any, k: int, design: Any):
    """The part of the design whose sections carry a fill path (all of it for a generator's design)."""
    import shapely
    from shapely.geometry import Point
    pts = [Point(*pf.vertices[0]) for pf in _paths_by_k(plan, _cache(plan)).get(k, [])
           if pf.kind == "fill" and pf.vertices]
    if not pts:                                        # a generator's design without fill paths: all of it
        return design if k in (getattr(plan, "design", None) or {}) else _empty()
    polys = [g for g in getattr(design, "geoms", [design]) if g.geom_type == "Polygon"]
    keep = [g for g in polys if any(g.buffer(1e-6).contains(p) for p in pts)]
    return shapely.union_all(keep) if keep else _empty()


def sample_layers(plan: Any, ks: Sequence[int], max_layers: Optional[int] = SUMMARY_MAX_LAYERS) -> list[int]:
    """At most `max_layers` of `ks`: runs of layers that draw the same section give their first, middle and last
    layer (the bead width still grows with height there); then evenly spaced among those."""
    ks = sorted(int(k) for k in ks)
    if not max_layers or len(ks) <= max_layers:
        return ks
    c = _cache(plan)
    runs, cur, last = [], [], None
    for k in ks:
        g = _geometry_key(plan, k, c)
        if cur and g != last:
            runs.append(cur)
            cur = []
        cur.append(k)
        last = g
    if cur:
        runs.append(cur)
    pick = sorted({r[i] for r in runs for i in {0, len(r) // 2, len(r) - 1}})
    if len(pick) > max_layers:
        idx = np.unique(np.linspace(0, len(pick) - 1, max_layers).round().astype(int))
        pick = [pick[i] for i in idx]
    return pick


def _layer_numbers(plan: Any, k: int) -> dict:
    """The summary's numbers of layer k without its print order or its double deposition (neither changes what is
    covered): the beads of the layer's last copy pass straight from the plan, unioned; cached for layers that repeat
    the same beads (fix round: a lattice candidate in well under the playback's per-layer cost)."""
    import hashlib
    import shapely
    from shapely.geometry import Point
    c = _cache(plan)
    nums = c.setdefault("nums", {})
    if k in nums:
        return nums[k]
    design, src = layer_design(plan, k)
    p = max(1, int(plan.passes)) - 1
    beads, h = [], hashlib.blake2b(digest_size=16)
    for pf in _paths_by_k(plan, c).get(k, []):
        w = bead_width_mm(plan.profile, _n_at(plan, pf, k, p, c))
        v = np.round(np.asarray(pf.vertices, dtype=float), 6)
        h.update(v.tobytes()); h.update(np.asarray([w, float(pf.closed)]).tobytes())
        beads.append((pf, w))
    for col in plan.columns:
        xy = col.center_at(k)
        if xy is not None and col.drops_at(k) > 0:
            from ..lisp.emit import arc_radius_mm
            r = printed_arc_radius_mm(arc_radius_mm(plan, col, None, k), plan.profile.droplet_mm,
                                      plan.profile.arc_stroke_mm)                            # v1.6 M1; per layer
            h.update(np.asarray([xy[0], xy[1], r]).tobytes())
            beads.append((("drop", xy), 2.0 * r))
    key = (h.hexdigest(), _geom_signature(design))
    by_sig = c.setdefault("nums_sig", {})
    if key in by_sig:
        nums[k] = dict(by_sig[key], k=k)
        return nums[k]
    geoms = []
    lines = c.setdefault("polyline", {})                # the same paths repeat over layers: densify once
    for item, w in beads:
        if isinstance(item, tuple):
            geoms.append(Point(*item[1]).buffer(w / 2.0, quad_segs=QUAD_SEGS))
        else:
            pk = (_path_key(item), np.asarray(item.bulges, dtype=float).round(9).tobytes())
            if pk not in lines:
                lines[pk] = bulge_polyline(item.vertices, item.bulges, item.closed)
            geoms.append(_bead(lines[pk], w))
    dep = shapely.union_all(geoms) if geoms else _empty()
    L = plan.profile.line_width_mm
    if design is None or design.is_empty or design.area <= 0:
        out = {"k": k, "coverage": 1.0, "largest_gap_um": 0.0, "gap_area_um2": 0.0, "gaps": _empty(),
               "design": design, "src": src}
    else:
        raw = shapely.difference(design, dep) if not dep.is_empty else design
        gaps = gap_geometry(design, dep, L, raw=raw)
        covered = design.area - raw.area                # area(design ∩ deposited) without a second overlay
        out = {"k": k, "coverage": max(0.0, min(1.0, covered / design.area)),
               "largest_gap_um": largest_inscribed_diameter_mm(gaps) * 1000.0,
               "gap_area_um2": float(gaps.area) * 1e6, "gaps": gaps, "design": design, "src": src}
    out["dense"] = out["coverage"] >= 1.0 - DENSE_TOL and (out["gaps"] is None or out["gaps"].is_empty)
    by_sig[key] = out
    nums[k] = out
    return out


def fill_gap_findings(plan: Any, ks: Optional[Sequence[int]] = None, *,
                      max_layers: Optional[int] = SUMMARY_MAX_LAYERS) -> list[dict]:
    """FILL_GAP (a coverage finding shown in the UI, NOT a flag — v1.0): filled sections that keep gaps after the
    sliver filter. [{k, gap_area_um2, largest_gap_um, coverage}] for the layers looked at."""
    ks = _filled_layers(plan) if ks is None else [int(k) for k in ks]
    ks = sample_layers(plan, ks, max_layers)
    out = []
    L = plan.profile.line_width_mm
    for k in ks:
        cov = _layer_numbers(plan, k)
        if cov["gaps"] is None or cov["gaps"].is_empty:
            continue
        area = _filled_area(plan, k, cov["design"])
        if area is cov["design"]:                       # the whole design is filled: the layer's own numbers
            out.append({"k": k, "gap_area_um2": round(cov["gap_area_um2"], 1),
                        "largest_gap_um": round(cov["largest_gap_um"], 1), "coverage": round(cov["coverage"], 6)})
            continue
        g = _drop_slivers(cov["gaps"].intersection(area), (GAP_MIN_FRAC_OF_L * L) ** 2) if not area.is_empty \
            else area
        if g.is_empty:
            continue
        out.append({"k": k, "gap_area_um2": round(float(g.area) * 1e6, 1),
                    "largest_gap_um": round(largest_inscribed_diameter_mm(g) * 1000.0, 1),
                    "coverage": round(cov["coverage"], 6)})
    return out


def coverage_summary(plan: Any, ks: Optional[Sequence[int]] = None, *,
                     max_layers: Optional[int] = SUMMARY_MAX_LAYERS) -> dict:
    """JSON-able block for `SliceResult.summary()["coverage"]` (the pipeline wires it; the verdict and the flags are
    unchanged): coverage of the filled layers (sampled evenly when there are more than `max_layers`), the worst one,
    the largest gap and the FILL_GAP findings."""
    all_ks = _filled_layers(plan) if ks is None else [int(k) for k in ks]
    look = sample_layers(plan, all_ks, max_layers)
    rows = []
    for k in look:
        cov = _layer_numbers(plan, k)
        rows.append({"k": k, "coverage": round(cov["coverage"], 6), "largest_gap_um": round(cov["largest_gap_um"], 1),
                     "gap_area_um2": round(cov["gap_area_um2"], 1), "dense": bool(cov["dense"])})
    finds = fill_gap_findings(plan, look, max_layers=None)
    worst = min(rows, key=lambda r: (r["coverage"], -r["largest_gap_um"])) if rows else None
    return {"filled_layers": len(all_ks), "layers_checked": len(look), "sampled": len(look) < len(all_ks),
            "mean_coverage": (round(float(np.mean([r["coverage"] for r in rows])), 6) if rows else None),
            "min_coverage": (worst["coverage"] if worst else None), "worst_layer": (worst["k"] if worst else None),
            "largest_gap_um": (max(r["largest_gap_um"] for r in rows) if rows else 0.0),
            "dense": bool(rows) and all(r["dense"] for r in rows),
            "fill_gap": finds, "fill_gap_layers": [f["k"] for f in finds], "layers": rows, "basis": COVERAGE_BASIS}


# --------------------------------------------------------------------------- #
# a picture of one layer (the CLI `coverage --png`, the builders' checks)
# --------------------------------------------------------------------------- #
#: overlay colours (the plan's: gaps red, spill amber, double deposition a tint)
COLORS = {"design": "#e6e6e6", "deposited": "#4a7fd0", "overlap": "#1b3a6b", "spill": "#f0a020", "gaps": "#e02020",
          "path": "#111111", "travel": "#777777"}


def _add_geom(ax, geom, **kw) -> None:
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    if geom is None or geom.is_empty:
        return
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon" or g.is_empty:
            continue
        verts, codes = [], []
        for ring in [g.exterior] + list(g.interiors):
            xy = np.asarray(ring.coords)
            verts += xy.tolist()
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), **kw))


def draw_layer(ax, plan: Any, k: int, *, cov: Optional[LayerCoverage] = None, lines: bool = True,
               title: Optional[str] = None) -> LayerCoverage:
    """Draw layer k's coverage on a matplotlib Axes: design (grey), deposited beads (blue), double deposition (dark
    tint), spill (amber), gaps (red), centre lines and travel (dashed)."""
    cov = cov or layer_coverage(plan, k)
    _add_geom(ax, cov.design, facecolor=COLORS["design"], edgecolor="#999999", lw=0.4)
    _add_geom(ax, cov.deposited, facecolor=COLORS["deposited"], edgecolor="none", alpha=0.85)
    _add_geom(ax, cov.overlap, facecolor=COLORS["overlap"], edgecolor="none", alpha=0.55)
    _add_geom(ax, cov.spill, facecolor=COLORS["spill"], edgecolor="none", alpha=0.9)
    _add_geom(ax, cov.gaps, facecolor=COLORS["gaps"], edgecolor="none")
    if lines:
        for s in deposition_sequence(plan, k):
            if s.kind == "path":
                ax.plot(s.points[:, 0], s.points[:, 1], color=COLORS["path"], lw=0.35)
            elif s.kind == "travel" and s.length_mm > 0:
                ax.plot(s.points[:, 0], s.points[:, 1], color=COLORS["travel"], lw=0.35, ls=(0, (3, 3)))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    t = title if title is not None else f"{plan.name} — layer {k}"
    ax.set_title(f"{t}\ncoverage {cov.coverage:.1%} · largest gap {cov.largest_gap_um:.0f} µm · spill "
                 f"{cov.spill.area * 1e6:,.0f} µm² (ours)", fontsize=9, loc="left")
    return cov


def coverage_png(plan: Any, k: int, *, width_px: int = 1100, title: Optional[str] = None) -> bytes:
    """PNG bytes of `draw_layer` (legend included)."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    fig = Figure(figsize=(width_px / 100, width_px / 100 * 0.85), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.09, 0.08, 0.88, 0.80])
    draw_layer(ax, plan, k, title=title)
    ax.legend(handles=[Patch(color=COLORS[c], label=lab) for c, lab in (
        ("design", "design"), ("deposited", "deposited"), ("overlap", "deposited twice"), ("spill", "spill"),
        ("gaps", "gap"))], loc="upper right", fontsize=8, framealpha=0.85)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
