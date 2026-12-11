"""
ajslice.optimize.pattern — F2 `lattice_coarsen` (the coasters) and F3 `thicken_strokes` (design specification, F3).
module.

process rule: changing the cell count is fine; offer two options — "fewer unit cells and higher thickness (IE max
infills for high electrode utilization)" and "smaller unit cells, and a greater number (if printing at scale)".
"Removing details should NOT be done, it should instead be redesigned to maintain the general appearance."

F2 lattice_coarsen (ours):
* detection per section: the holes (interiors) → centroids → nearest-neighbour vectors → a hex / square / oblique
  basis (one hole per cell) and how regular it is; else rings about the centre (rotational); else holes that repeat
  (similar areas); the hole shape = the mean radial profile of the holes about their centroids; the strut width s0 = the
  median distance from a hole to its nearest hole, the hole width h0 = the median of 2 × the largest inscribed radius,
  the cell size a = the median centroid spacing; the symmetry order of the hole layout about the section centre;
* re-tiling inside the ORIGINAL outline (kept exactly) with a solid border band ≥ BAND_BEADS × L (or the original band
  when wider), only complete holes:
  - "utilization" — the fewest cells that still read as the pattern: the largest scale that keeps ≥ `min_rings` rings
    of cells around the centre ((2·min_rings + 1) cells across the inner width); struts ≥ 2 L, holes at the smallest
    that stays open (clearance_at(n) + L) → the most solid;
  - "fine" — the most cells that print: struts = 1.25 L, holes = clearance_at(n) + margin (margin = L/2 [ASSUMED]);
  a one-hole-per-cell lattice is re-tiled with its scaled basis; a ROTATIONAL pattern (rings of holes) is shrunk
  about its centre to the printable minimum and the freed border is filled with more rings of its outer motif, each
  ring's count a multiple of the pattern's rotational order (QA M6: user/process coasters never got this variant); other
  multi-hole patterns are scaled about the centre (never below their own size) and their holes re-sized;
  the fine variant is capped at MAX_FINE_FEATURES print features (≈ PATHS_PER_HOLE_LAYER per hole and layer — QA m10:
  the uncapped 8 mm hex disc was a 389,000-feature .lsp), said in the report;
* non-periodic art: narrow gaps are opened to clearance + margin, and every stroke the opening thins below one bead is
  redrawn as a full bead on its skeleton (F3); strokes left closer than the clearance merge into one (they would merge
  in print) — never deleted.
F3 thicken_strokes: strokes narrower than one bead are redrawn at the full bead width L on their skeleton (raster medial
axis, scikit-image) and merged with neighbours closer than the clearance into one stroke — material is only added.

L = the 1-layer printed line width (the design width); clearance_at(n) = the preset's design gap that stays open at n
layers (it carries the bead growth with height), n = the stack's layer count.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .contracts import OpReport, SectionStack
from .registry import register

VARIANTS = ("utilization", "fine")
#: border band of solid around the re-tiled holes, in line widths, per variant (≥ 1–2 beads — brief)
BAND_BEADS = {"utilization": 2.0, "fine": 1.25}
#: struts per variant, in line widths (brief: utilization ≥ 2 beads, fine = 1 bead)
#: fine: 1.25 rather than exactly one bead (fix round 2) — a strut exactly one line wide vanishes when the slicer insets
#: the outline bead by L/2 (fill edges "auto" / "inset"), so the slicer falls back to the contour and its beads close
#: half a line into every opening (GAP on user/process coasters); a quarter line more keeps the inset, the openings print at
#: their design width [ASSUMED] (ours)
STRUT_BEADS = {"utilization": 2.0, "fine": 1.25}
#: fine holes: clearance_at(n) + this × L [ASSUMED] (ours)
FINE_MARGIN_L = 0.5
#: utilization holes: clearance_at(n) + this × L (brief: "holes ≥ clearance + 1 bead")
UTIL_MARGIN_L = 1.0
#: a pattern needs at least this many holes to be a pattern (ours) …
MIN_HOLES = 7
#: … free-form art needs at least this many openings in a body (one cavity is no pattern: F2 leaves it to F1 / F3 —
#: parent fix round, the scalloped cup's duplicate candidates)
MIN_ART_HOLES = 3
#: … and this many to be re-tiled as a one-hole lattice (a handful of holes is a motif, not a lattice) (ours)
MIN_LATTICE_HOLES = 12
#: lattice regularity: fraction of holes within LATTICE_TOL × a of a lattice point (ours)
LATTICE_TOL = 0.18
LATTICE_MIN_FIT = 0.6
#: holes "repeat" when the coefficient of variation of their areas (or widths) is below this (ours)
REPEAT_CV = 0.25
#: … and their nearest-neighbour spacing varies less than this (ours, fix round: Eiffel / Benchy openings are no pattern)
SPACING_CV = 0.5
#: the fine variant's size cap: at most this many print features (each a shutter cycle) — QA m10 / coordinator
#: 2026-10-31 ("≤ ~50k features") (ours)
MAX_FINE_FEATURES = 50_000
#: print features per hole per layer (its outline + the fill pieces it cuts): QA m10 measured 389,000 paths for 631
#: holes × 200 layers = 3.1 (ours)
PATHS_PER_HOLE_LAYER = 3.0
#: rasters for F3: pixel = L / RASTER_PER_L (ours)
RASTER_PER_L = 6.0
#: largest raster side (pixels) for F3 (ours; coarser pixels beyond)
RASTER_MAX_SIDE = 2400


def _cancelled(cancel) -> None:
    if cancel is not None and cancel():
        from ..progress import Cancelled
        raise Cancelled("pattern operator cancelled")


def _polys(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]


def _sig(geom) -> tuple:
    """A geometry key for "the same section" up to float noise and ring start points: polygon / hole / vertex counts,
    area, bounds and centroid to 0.1 µm (ours) — prismatic stacks repeat one section over hundreds of layers."""
    if geom is None or geom.is_empty:
        return ("empty",)
    polys = _polys(geom)
    nh = sum(len(P.interiors) for P in polys)
    nv = sum(len(P.exterior.coords) + sum(len(r.coords) for r in P.interiors) for P in polys)
    c = geom.centroid
    return (len(polys), nh, nv, round(geom.area, 8), tuple(round(v, 4) for v in geom.bounds), round(c.x, 5),
            round(c.y, 5), round(geom.length, 5))


def _profile_numbers(stack: SectionStack, profile: Any) -> tuple[float, float]:
    from ..preview.coverage import bead_width_mm
    L = bead_width_mm(profile, 1)
    n = max(1, sum(1 for s in stack.sections if s is not None and not s.is_empty))
    return L, profile.clearance_at_mm(n)


def _new_stack(stack: SectionStack, secs: list, op: str, params: Optional[dict] = None) -> SectionStack:
    """A new stack with `secs`; meta["ops"] gains {"op": name, "params": {...}} (B3's candidate provenance)."""
    return SectionStack(sections=secs, z_mm=list(stack.z_mm), layer_height_mm=stack.layer_height_mm, name=stack.name,
                        pillars=list(stack.pillars),
                        meta={**stack.meta, "ops": list(stack.meta.get("ops", [])) + [{"op": op,
                                                                                         "params": dict(params or {})}]})


def _volumes(old: list, new: list, h: float) -> tuple[float, float]:
    add = rem = 0.0
    cache: dict = {}
    for a, b in zip(old, new):
        if a is b:
            continue
        key = (_sig(a), id(b))
        if key not in cache:
            ea = a if a is not None else None
            if ea is None or ea.is_empty:
                cache[key] = (0.0 if b is None or b.is_empty else b.area, 0.0)
            elif b is None or b.is_empty:
                cache[key] = (0.0, ea.area)
            else:
                cache[key] = (b.difference(ea).area, ea.difference(b).area)
        da, dr = cache[key]
        add += da * h
        rem += dr * h
    return add, rem


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
def holes_of(section) -> list[dict]:
    """Every hole (interior ring) of a section: {poly, outer (the polygon index), c (centroid), area, width (2 × the
    largest inscribed radius, mm)}."""
    import shapely
    from shapely.geometry import Polygon
    out = []
    for pi, P in enumerate(_polys(section)):
        for ring in P.interiors:
            h = Polygon(ring)
            if h.is_empty or h.area <= 0:
                continue
            c = h.centroid
            w = 2.0 * float(shapely.maximum_inscribed_circle(h, max(1e-5, math.sqrt(h.area) / 200)).length)
            out.append({"poly": h, "outer": pi, "c": (c.x, c.y), "area": h.area, "width": w})
    return out


def _basis(cents: np.ndarray, a: float) -> Optional[dict]:
    """A one-hole-per-cell lattice basis from nearest-neighbour vectors (hex / square / oblique) and its fit."""
    from scipy.spatial import cKDTree
    tree = cKDTree(cents)
    k = min(7, len(cents))
    d, idx = tree.query(cents, k=k)
    vecs = []
    for i in range(len(cents)):
        for j in range(1, k):
            if 0.75 * a <= d[i, j] <= 1.3 * a:
                v = cents[idx[i, j]] - cents[i]
                vecs.append(v)
    if len(vecs) < 6:
        return None
    V = np.asarray(vecs)
    ang = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 180.0
    # cluster the directions (mod 180°) on a 2° histogram
    hist, edges = np.histogram(ang, bins=90, range=(0, 180))
    peaks = []
    h2 = hist.copy()
    for _ in range(4):
        m = int(np.argmax(h2))
        if h2[m] < max(3, 0.08 * len(ang)):
            break
        peaks.append(m)
        for q in range(m - 4, m + 5):
            h2[q % 90] = 0
    if len(peaks) < 2:
        return None
    dirs = []
    for m in peaks:
        c = (edges[m] + edges[m + 1]) / 2
        sel = np.abs(((ang - c + 90) % 180) - 90) <= 6
        th = np.radians(ang[sel])
        # mean direction mod 180: double-angle mean
        mth = 0.5 * math.atan2(np.mean(np.sin(2 * th)), np.mean(np.cos(2 * th)))
        lens = np.hypot(V[sel, 0], V[sel, 1])
        dirs.append((math.degrees(mth) % 180.0, float(np.median(lens)), int(sel.sum())))
    dirs.sort(key=lambda t: -t[2])
    a1, l1, _ = dirs[0]
    diffs = sorted((((d_[0] - a1 + 90) % 180) - 90, d_) for d_ in dirs[1:])
    kind = "oblique"
    second = None
    for dd, d_ in diffs:
        if abs(abs(dd) - 60) <= 6:
            kind, second = "hex", d_
            break
    if second is None:
        for dd, d_ in diffs:
            if abs(abs(dd) - 90) <= 6:
                kind, second = "square", d_
                break
    if second is None:
        second = dirs[1]
    e1 = l1 * np.array([math.cos(math.radians(a1)), math.sin(math.radians(a1))])
    a2 = second[0]
    e2 = second[1] * np.array([math.cos(math.radians(a2)), math.sin(math.radians(a2))])
    if kind == "hex":                                   # an exact hex basis: |e2| = |e1|, 60° apart
        l = 0.5 * (l1 + second[1])
        sgn = 1.0 if ((a2 - a1) % 180.0) < 90 else -1.0
        e1 = l * np.array([math.cos(math.radians(a1)), math.sin(math.radians(a1))])
        e2 = l * np.array([math.cos(math.radians(a1 + sgn * 60)), math.sin(math.radians(a1 + sgn * 60))])
    elif kind == "square":
        l = 0.5 * (l1 + second[1])
        e1 = l * np.array([math.cos(math.radians(a1)), math.sin(math.radians(a1))])
        e2 = np.array([-e1[1], e1[0]])
    B = np.column_stack([e1, e2])
    if abs(np.linalg.det(B)) < 1e-12:
        return None
    return {"kind": kind, "e1": e1, "e2": e2}


def _lattice_fit(cents: np.ndarray, basis: dict, origin: np.ndarray, a: float) -> float:
    B = np.column_stack([basis["e1"], basis["e2"]])
    uv = np.linalg.solve(B, (cents - origin).T).T
    near = np.rint(uv)
    err = np.hypot(*((uv - near) @ B.T).T)
    return float(np.mean(err <= LATTICE_TOL * a))


def _symmetry_order(cents: np.ndarray, center, a: float) -> int:
    """The highest rotational order n (of 2, 3, 4, 5, 6, 8, 10, 12) that maps the hole centroids onto themselves (80 %
    within 0.2 × the cell size); 1 when none does."""
    from scipy.spatial import cKDTree
    if len(cents) < 2:
        return 1
    P = cents - np.asarray(center)
    tree = cKDTree(P)
    best = 1
    for n in (2, 3, 4, 5, 6, 8, 10, 12):
        t = 2 * math.pi / n
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        d, _ = tree.query(P @ R.T)
        if np.mean(d <= 0.2 * a) >= 0.8:
            best = n
    return best


def _rings(cents: np.ndarray, center, a: float) -> Optional[list]:
    """Holes on rings about the centre: [(radius, count)] when ≥ 2 rings hold ≥ 70 % of the holes, else None."""
    P = cents - np.asarray(center)
    r = np.hypot(P[:, 0], P[:, 1])
    order = np.argsort(r)
    rs = r[order]
    groups, cur = [], [rs[0]]
    for v in rs[1:]:
        if v - cur[-1] <= 0.25 * a:
            cur.append(v)
        else:
            groups.append(cur)
            cur = [v]
    groups.append(cur)
    rings = [(float(np.mean(g)), len(g)) for g in groups if len(g) >= 3 and (max(g) - min(g)) <= 0.25 * a]
    if len(rings) >= 2 and sum(n for _, n in rings) >= 0.7 * len(cents):
        return rings
    return None


def mean_hole(holes: list, n: int = 180) -> Optional[np.ndarray]:
    """The mean radial profile r(θ) of the holes about their centroids (global orientation), mm."""
    from .contour import radial_profile
    rs = []
    for h in holes:
        r = radial_profile(np.asarray(h["poly"].exterior.coords), h["c"], n)
        if np.all(np.isfinite(r)):
            rs.append(r)
    if not rs:
        return None
    return np.mean(np.vstack(rs), axis=0)


def detect_pattern(section, L: float) -> dict:
    """What repeats in a section: kind ("hex" | "square" | "oblique" | "rotational" | "repeated" | "art" | "none"),
    holes, cell size (mm), strut / hole widths, the basis / origin of a one-hole lattice, the symmetry order."""
    import shapely
    from shapely.strtree import STRtree
    polys = _polys(section)
    holes = holes_of(section)
    out = {"kind": "none", "holes": len(holes), "hole_list": holes, "polys": polys}
    if not polys:
        return out
    exts = shapely.union_all([shapely.Polygon(P.exterior) for P in polys])
    c = exts.centroid
    out["center"] = (c.x, c.y)
    if len(holes) < MIN_HOLES:
        out["kind"] = "art" if holes else "none"
        out["symmetry"] = 1
        return out
    from scipy.spatial import cKDTree
    areas = np.array([h["area"] for h in holes])
    med = float(np.median(areas))
    lattice_holes = [h for h in holes if med / 3.0 <= h["area"] <= med * 3.0]
    other = [h for h in holes if h not in lattice_holes]
    cv = float(np.std([h["area"] for h in lattice_holes]) / max(np.mean([h["area"] for h in lattice_holes]), 1e-18))
    # stripes / slots: equal widths, different lengths — they repeat too (fix round: user/process striped coasters)
    widths = np.array([h["width"] for h in holes])
    cv_w = float(np.std(widths) / max(np.mean(widths), 1e-18))
    if cv > REPEAT_CV and cv_w <= REPEAT_CV:
        lattice_holes, other, cv = list(holes), [], cv_w
    cents = np.array([h["c"] for h in lattice_holes])
    d, _ = cKDTree(cents).query(cents, k=2)
    a = float(np.median(d[:, 1]))
    cv_d = float(np.std(d[:, 1]) / max(a, 1e-18))
    tree = STRtree([h["poly"] for h in lattice_holes])
    struts = []
    for i, h in enumerate(lattice_holes):
        j = tree.query_nearest(h["poly"], exclusive=True, all_matches=False)
        if len(j):
            struts.append(h["poly"].distance(lattice_holes[int(j[0])]["poly"]))
    s0 = float(np.median(struts)) if struts else 0.0
    h0 = float(np.median([h["width"] for h in lattice_holes]))
    ring_d = [P.exterior.distance(h["poly"]) for h in lattice_holes for P in [polys[h["outer"]]]]
    band0 = float(min(ring_d)) if ring_d else 0.0
    out.update({"a": a, "s0": s0, "h0": h0, "band0": band0, "cv": cv, "cv_spacing": cv_d,
                "lattice_holes": lattice_holes, "other_holes": other,
                "symmetry": _symmetry_order(cents, out["center"], a) if a > 0 else 1})
    if a <= 0.25 * max(h0, 1e-9) or len(lattice_holes) < MIN_HOLES or cv_d > SPACING_CV:
        out["kind"] = "art"                              # no repeat: a handful of openings, or irregular spacing
        return out
    basis = _basis(cents, a)
    if basis is not None:
        o = cents[int(np.argmin(np.hypot(*(cents - np.asarray(out["center"])).T)))]
        fit = _lattice_fit(cents, basis, o, a)
        out.update({"basis": basis, "origin": o, "fit": fit})
        if fit >= LATTICE_MIN_FIT and cv <= REPEAT_CV and len(lattice_holes) >= MIN_LATTICE_HOLES:
            out["kind"] = basis["kind"]
            out["shape"] = mean_hole(lattice_holes)
            return out
    rings = _rings(cents, out["center"], a)
    if rings is not None:
        out.update({"kind": "rotational", "rings": rings})
        return out
    out["kind"] = "repeated" if cv <= REPEAT_CV else "art"
    return out


# --------------------------------------------------------------------------- #
# re-tiling
# --------------------------------------------------------------------------- #
def _hole_poly(shape_r: np.ndarray, center, scale: float, delta: float):
    from shapely.geometry import Polygon
    th = np.arange(len(shape_r)) * (2 * math.pi / len(shape_r))
    r = shape_r * scale
    P = Polygon(np.column_stack([center[0] + r * np.cos(th), center[1] + r * np.sin(th)]))
    if abs(delta) > 1e-12:
        P = P.buffer(delta, quad_segs=8)
    return P


def _inner_region(det: dict, band: float):
    import shapely
    parts = []
    for P in det["polys"]:
        q = shapely.Polygon(P.exterior).buffer(-band, quad_segs=8)
        if not q.is_empty:
            parts.append(q)
    inner = shapely.union_all(parts) if parts else shapely.Polygon()
    for h in det.get("other_holes", []):
        inner = inner.difference(h["poly"].buffer(band, quad_segs=8))
    return inner


def _min_width(geom) -> float:
    if geom.is_empty:
        return 0.0
    mrr = geom.minimum_rotated_rectangle
    xy = np.asarray(mrr.exterior.coords)[:4]
    e = [math.dist(xy[i], xy[(i + 1) % 4]) for i in range(4)]
    return float(min(e))


def _rebuild(det: dict, holes_new: list):
    import shapely
    out = []
    keep_other = [h["poly"] for h in det.get("other_holes", [])]
    for pi, P in enumerate(det["polys"]):
        ext = shapely.Polygon(P.exterior)
        cut = [h for h in holes_new if ext.contains(h)] + [h for h in keep_other if ext.contains(h)]
        out.append(ext.difference(shapely.union_all(cut)) if cut else ext)
    return shapely.union_all(out)


def _retile_lattice(det: dict, f: float, delta: float, inner) -> list:
    """Holes of the one-hole lattice scaled by f (basis and hole) and offset by delta, complete inside `inner`."""
    from shapely.prepared import prep
    e1, e2 = det["basis"]["e1"] * f, det["basis"]["e2"] * f
    o = np.asarray(det["origin"], dtype=float)
    B = np.column_stack([e1, e2])
    x0, y0, x1, y1 = inner.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    uv = np.linalg.solve(B, (corners - o).T).T
    i0, i1 = int(math.floor(uv[:, 0].min())) - 1, int(math.ceil(uv[:, 0].max())) + 1
    j0, j1 = int(math.floor(uv[:, 1].min())) - 1, int(math.ceil(uv[:, 1].max())) + 1
    pin = prep(inner)
    proto = _hole_poly(det["shape"], (0.0, 0.0), f, delta)
    from shapely import affinity
    out = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            p = o + i * e1 + j * e2
            if not (x0 - 1e-9 <= p[0] <= x1 + 1e-9 and y0 - 1e-9 <= p[1] <= y1 + 1e-9):
                continue
            h = affinity.translate(proto, p[0], p[1])
            if pin.contains(h):
                out.append(h)
    return out


def _retile_scaled(det: dict, f: float, delta: float, inner, min_width: float) -> list:
    """Rotational / multi-hole patterns: the holes scaled by f about the body's centre and offset by delta, clipped to
    `inner` — a hole that is cut by the border band keeps its inside part when at least half of it is inside;
    a smaller cut-off fragment becomes part of the band, and a clipped piece is opened (radius ½ · `min_width`) so no
    tail or sliver narrower than `min_width` is left (fix round: clean clipped fragments)."""
    import shapely
    from shapely import affinity
    cx, cy = det["center"]
    out = []
    r_open = 0.45 * min_width
    for h in det["lattice_holes"]:
        q = affinity.scale(h["poly"], f, f, origin=(cx, cy))
        if abs(delta) > 1e-12:
            q = q.buffer(delta, quad_segs=8)
        if q.is_empty or q.area <= 0:
            continue
        piece = q.intersection(inner)
        if piece.is_empty:
            continue
        if piece.area < 0.999 * q.area:                       # cut by the band
            if piece.area < 0.5 * q.area and min_width > 0:
                continue                                       # a fragment: it joins the band
            if r_open > 0:
                piece = piece.buffer(-r_open, quad_segs=6).buffer(r_open, quad_segs=6).intersection(inner)
        for pp in _polys(piece):
            w = 2.0 * float(shapely.maximum_inscribed_circle(pp, max(1e-5, math.sqrt(pp.area) / 200)).length)
            if w >= min_width:
                out.append(pp)
    return out


def motif_lattice(det: dict) -> Optional[dict]:
    """A tiling with several holes per cell (user/process coasters: stars of slots, chevrons, asanoha): two translations
    T1, T2 that map many holes onto holes of the same shape and orientation, and the motif — one hole per (shape,
    position in the cell), the one nearest the centre. {"T1", "T2", "motif": [(poly about its centroid, u, v)],
    "pairs"} or None (rings of holes have no such translations)."""
    from shapely import affinity
    holes = det.get("lattice_holes") or []
    if len(holes) < MIN_HOLES:
        return None
    a = float(det.get("a", 0.0))
    if a <= 0:
        return None
    norm = [affinity.translate(h["poly"], -h["c"][0], -h["c"][1]) for h in holes]
    types, reps = [], []                                # same shape AND orientation (no rotation)
    for i, P in enumerate(norm):
        for t, j in enumerate(reps):
            Q = norm[j]
            if abs(P.area - Q.area) <= 0.15 * Q.area and P.symmetric_difference(Q).area <= 0.2 * Q.area:
                types.append(t)
                break
        else:
            types.append(len(reps))
            reps.append(i)
    C = np.array([h["c"] for h in holes])
    tol = 0.15 * a
    vecs = []
    for t in range(len(reps)):
        idx = [i for i, tt in enumerate(types) if tt == t]
        if len(idx) < 2:
            continue
        P = C[idx]
        D = (P[None, :, :] - P[:, None, :]).reshape(-1, 2)
        D = D[(D[:, 0] > tol) | ((np.abs(D[:, 0]) <= tol) & (D[:, 1] > tol))]
        vecs.append(D)
    if not vecs:
        return None
    V = np.vstack(vecs)
    # cluster the difference vectors on a grid of `tol` (a cluster = a cell and its 8 neighbours; centre = their mean)
    keys = np.round(V / tol).astype(np.int64)
    uniq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    index = {tuple(k): i for i, k in enumerate(uniq.tolist())}
    sums = np.zeros((len(uniq), 2))
    np.add.at(sums, inv, V)
    neigh = np.zeros(len(uniq), dtype=np.int64)
    nsum = np.zeros((len(uniq), 2))
    offs = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    for i, (kx, ky) in enumerate(uniq.tolist()):
        for dx, dy in offs:
            j = index.get((kx + dx, ky + dy))
            if j is not None:
                neigh[i] += cnt[j]
                nsum[i] += sums[j]
    peak = [i for i, (kx, ky) in enumerate(uniq.tolist())       # local maxima of the neighbourhood count
            if all(neigh[i] >= neigh[index[(kx + dx, ky + dy)]] for dx, dy in offs if (kx + dx, ky + dy) in index)]
    centers = [nsum[i] / max(neigh[i], 1) for i in peak]
    counts = [int(neigh[i]) for i in peak]
    order = np.argsort([math.hypot(*cc) for cc in centers])
    centers = [centers[i] for i in order]
    counts = [counts[i] for i in order]
    need = max(3, int(0.25 * len(holes)))
    good = [(np.asarray(cc), n) for cc, n in zip(centers, counts) if n >= need]
    if not good:
        return None
    T1 = good[0][0]
    T2 = None
    for cc, _ in good[1:]:
        ang = abs(math.degrees(math.atan2(T1[0] * cc[1] - T1[1] * cc[0], float(T1 @ cc))))
        if 25.0 <= ang <= 155.0:
            T2 = cc
            break
    if T2 is None:
        return None
    B = np.column_stack([T1, T2])
    cx, cy = det["center"]
    uv = np.linalg.solve(B, (C - np.array([cx, cy])).T).T
    frac = uv - np.round(uv)                            # the position in the cell about the centre, [-½, ½)
    # one hole per position in the cell: the commonest shape there (a hole clipped by the border is a rarer "shape" at
    # the same position — never both), the one nearest the centre
    members = {t: types.count(t) for t in set(types)}
    order = sorted(range(len(holes)), key=lambda i: (-members[types[i]], math.hypot(*(C[i] - (cx, cy)))))
    groups: list = []
    for i in order:
        f = frac[i]
        for g_ in groups:
            d = f - g_["f"]
            d -= np.round(d)
            if math.hypot(*(B @ d)) <= 2.0 * tol:
                break
        else:
            groups.append({"f": f, "i": i})
    motif = [(norm[g_["i"]], float(g_["f"][0]), float(g_["f"][1])) for g_ in groups]
    if not motif:
        return None
    cell = abs(float(T1[0] * T2[1] - T1[1] * T2[0]))
    covered = sum(h.area for h, _, _ in motif) / max(cell, 1e-18)
    if covered >= 0.95:                                 # holes cover the whole cell: not a tiling of openings
        return None
    ml = {"T1": T1, "T2": T2, "motif": motif, "pairs": int(good[0][1])}
    # the tiling must BE the pattern: at its own scale it puts back ≥ 80 % of the holes and no two of its holes overlap
    import shapely
    region = shapely.union_all([shapely.Polygon(P.exterior) for P in det["polys"]]).buffer(0.05 * a)
    hs = _retile_motif(det, ml, 1.0, 0.0, region)
    if not hs:
        return None
    tree = shapely.STRtree(hs)
    for k, h in enumerate(hs):
        if any(int(j) > k and hs[int(j)].intersection(h).area > 1e-3 * h.area for j in tree.query(h)):
            return None
    matched = sum(1 for h in holes if any(hs[int(j)].symmetric_difference(h["poly"]).area < 0.2 * h["area"]
                                          for j in tree.query(h["poly"])))
    if matched < 0.8 * len(holes):
        return None
    ml["matched"] = matched
    return ml


def _retile_motif(det: dict, ml: dict, g: float, delta: float, inner) -> list:
    """The motif tiling scaled by g about the centre (cells and holes), holes offset by delta, complete holes inside
    `inner` only."""
    from shapely import affinity
    from shapely.prepared import prep
    cx, cy = det["center"]
    T1, T2 = ml["T1"] * g, ml["T2"] * g
    B = np.column_stack([T1, T2])
    x0, y0, x1, y1 = inner.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - np.array([cx, cy])
    uv = np.linalg.solve(B, corners.T).T
    i0, i1 = int(math.floor(uv[:, 0].min())) - 1, int(math.ceil(uv[:, 0].max())) + 1
    j0, j1 = int(math.floor(uv[:, 1].min())) - 1, int(math.ceil(uv[:, 1].max())) + 1
    pin = prep(inner)
    protos = []
    for P, u, v in ml["motif"]:
        q = affinity.scale(P, g, g, origin=(0.0, 0.0))
        if abs(delta) > 1e-12:
            q = q.buffer(delta, quad_segs=8)
        if not q.is_empty:
            protos.append((q, u, v))
    out = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            for q, u, v in protos:
                p = np.array([cx, cy]) + (i + u) * T1 + (j + v) * T2
                h = affinity.translate(q, p[0], p[1])
                if pin.contains(h):
                    out.append(h)
    return out


def _retile_rotational(det: dict, g: float, delta: float, inner, min_width: float,
                       min_strut: float = 0.0) -> tuple[list, int]:
    """Rings of holes (QA M6, "more, smaller cells"): the pattern scaled by g about its centre (`_retile_scaled`),
    then more rings of its OUTER ring's hole outward at the pattern's own ring pitch (× g), each ring's count = its
    circumference over the outer ring's spacing (× g), a multiple of the rotational order, only complete holes inside
    `inner`. Returns (holes, added)."""
    from shapely import affinity
    from shapely.prepared import prep
    holes = _retile_scaled(det, g, delta, inner, min_width)
    rings = sorted(det.get("rings") or [])
    if not rings or inner.is_empty:
        return holes, 0
    cx, cy = det["center"]
    a = float(det.get("a", 0.0)) or 1e-9
    radii = [r for r, _ in rings]
    dR = float(np.median(np.diff(radii))) if len(radii) >= 2 else a
    R_o, n_o = rings[-1]
    sym = max(1, int(det.get("symmetry", 1)))
    on_ring = [h for h in det["lattice_holes"] if abs(math.hypot(h["c"][0] - cx, h["c"][1] - cy) - R_o) <= 0.25 * a]
    if not on_ring or dR <= 0:
        return holes, 0
    ang = lambda h: math.atan2(h["c"][1] - cy, h["c"][0] - cx)
    h0 = min(on_ring, key=lambda h: abs(ang(h)))
    phi0 = math.degrees(ang(h0))
    proto = affinity.rotate(affinity.translate(h0["poly"], -h0["c"][0], -h0["c"][1]), -phi0, origin=(0.0, 0.0))
    proto = affinity.scale(proto, g, g, origin=(0.0, 0.0))
    if abs(delta) > 1e-12:
        proto = proto.buffer(delta, quad_segs=8)
    if proto.is_empty:
        return holes, 0
    spacing = 2 * math.pi * R_o / max(n_o, 1)
    pin = prep(inner)
    added = 0
    from shapely.strtree import STRtree
    for m in range(1, 200):
        r = g * (R_o + m * dR)
        n = int(2 * math.pi * r / (g * spacing))
        n -= n % sym
        if n < sym:
            break
        ring = []
        for i in range(n):
            phi = phi0 + 360.0 * i / n
            t = math.radians(phi)
            q = affinity.translate(affinity.rotate(proto, phi, origin=(0.0, 0.0)), cx + r * math.cos(t),
                                   cy + r * math.sin(t))
            if pin.contains(q):
                ring.append(q)
        if ring and min_strut > 0:                      # a new ring keeps a strut to what is there and within itself
            tree = STRtree(holes) if holes else None
            ok = []
            for q in ring:
                near = [] if tree is None else tree.query(q.buffer(min_strut))
                if any(holes[int(j)].distance(q) < min_strut for j in near):
                    continue
                if any(o.distance(q) < min_strut for o in ok):
                    continue
                ok.append(q)
            ring = ok
        if not ring:
            break
        holes += ring
        added += len(ring)
    return holes, added


def _cap_scale(build, f: float, holes: list, max_holes: int, f_max: float = math.inf) -> tuple[float, list]:
    """The smallest scale ≥ f (up to `f_max`) whose re-tiling `build(f)` has ≤ `max_holes` holes — the most cells
    within the size cap: grow until it fits, then bisect between the last too-many and the first that fits."""
    f_bad, f_ok, ok = f, None, None
    g = f
    for _ in range(12):
        if len(holes) <= max_holes:
            f_ok, ok = g, holes
            break
        f_bad = g
        g = min(f_max, g * max(1.05, math.sqrt(len(holes) / max_holes)))
        holes = build(g)
        if g >= f_max and len(holes) > max_holes:
            return g, holes
    if f_ok is None:
        return g, holes
    for _ in range(8):
        mid = 0.5 * (f_bad + f_ok)
        hs = build(mid)
        if len(hs) <= max_holes:
            f_ok, ok = mid, hs
        else:
            f_bad = mid
    return f_ok, ok


def _check(holes: list, L: float) -> dict:
    """The smallest strut between new holes and the smallest hole width (mm)."""
    import shapely
    from shapely.strtree import STRtree
    if not holes:
        return {"min_strut": None, "min_hole": None}
    tree = STRtree(holes)
    st = []
    for i, h in enumerate(holes):
        j = tree.query_nearest(h, exclusive=True, all_matches=False)
        if len(j):
            st.append(h.distance(holes[int(j[0])]))
    hw = [2.0 * float(shapely.maximum_inscribed_circle(h, max(1e-5, math.sqrt(h.area) / 200)).length) for h in holes]
    return {"min_strut": min(st) if st else None, "min_hole": min(hw)}


def _rings_scale(det: dict, W: float, min_rings: int) -> float:
    """A pattern scaled about its centre keeps ≥ `min_rings` rings of holes (as many holes as a hex patch of that many
    rings, 1 + 3m(m+1), or all of them) inside the inner width W: the largest such scale (≥ 1)."""
    hs = det["lattice_holes"]
    cx, cy = det["center"]
    d = sorted(math.hypot(h["c"][0] - cx, h["c"][1] - cy) for h in hs)
    K = min(len(d), 1 + 3 * min_rings * (min_rings + 1))
    ext = float(np.median([math.sqrt(max(0.0, (h["poly"].bounds[2] - h["poly"].bounds[0]) ** 2
                                         + (h["poly"].bounds[3] - h["poly"].bounds[1]) ** 2)) / 2.0 for h in hs]))
    need = d[K - 1] + ext
    return max(1.0, (W / 2.0) / max(need, 1e-9))


def _symmetric_holes(holes: list, center, n: int, tol: float) -> list:
    """v1.2 (process rule: "one single element will survive in an odd spot"): keep only holes whose whole orbit
    under the pattern's n-fold rotation about `center` is present, so identical elements get identical decisions — a
    re-tiling cut by the border band never leaves a lone or lopsided subset. n ≤ 1: unchanged."""
    if n <= 1 or len(holes) <= 1:
        if len(holes) == 1:
            h = holes[0]
            return holes if math.hypot(h.centroid.x - center[0], h.centroid.y - center[1]) <= tol else []
        return list(holes)
    cx, cy = float(center[0]), float(center[1])
    pts = np.array([[h.centroid.x, h.centroid.y] for h in holes])

    def subset(k: int) -> list:
        keep = []
        for i, (x, y) in enumerate(pts):
            ok = True
            for j in range(1, k):
                t = 2.0 * math.pi * j / k
                xr = cx + (x - cx) * math.cos(t) - (y - cy) * math.sin(t)
                yr = cy + (x - cx) * math.sin(t) + (y - cy) * math.cos(t)
                if float(np.min(np.hypot(pts[:, 0] - xr, pts[:, 1] - yr))) > tol:
                    ok = False
                    break
            if ok:
                keep.append(holes[i])
        return keep

    # the pattern's own order, else the largest of its sub-orders (k | n, k ≥ 2) that keeps the most holes: a 6-fold
    # pattern cut to 3 holes at 120° is still symmetric; a lone or lopsided remainder is not
    best: list = []
    for k in sorted({d for d in range(2, int(n) + 1) if int(n) % d == 0}, reverse=True):
        sub = subset(k)
        if len(sub) > len(best):
            best = sub
    return best


def _ring_of_openings(det: dict, h_t: float, s_t: float, inner) -> list:
    """v1.2: a pattern too small to keep its rings at a printable size becomes ONE ring of printable openings about
    its centre (the order of the pattern's own symmetry, or the largest divisor of it that fits), each opening the
    shape of the pattern's innermost hole sized to the hole target `h_t`, struts ≥ `s_t` between them and to the
    border band, plus a centre opening when one fits — symmetric, so no lone or off-centre survivor. [] when no
    ring of ≥ 2 openings fits."""
    import shapely
    from shapely import affinity
    hs = det.get("lattice_holes") or []
    n0 = int(det.get("symmetry", 1) or 1)
    if not hs or n0 < 2 or inner is None or inner.is_empty:
        return []
    cx, cy = det["center"]
    ring = [h for h in hs if math.hypot(h["c"][0] - cx, h["c"][1] - cy) > 0.25 * max(det.get("a", 0.0), 1e-9)]
    if not ring:
        return []
    proto = min(ring, key=lambda h: math.hypot(h["c"][0] - cx, h["c"][1] - cy))
    q = proto["poly"]
    w0 = 2.0 * float(shapely.maximum_inscribed_circle(q, max(1e-6, math.sqrt(q.area) / 200)).length)
    if w0 <= 0:
        return []
    q = affinity.scale(q, h_t / w0, h_t / w0, origin=(proto["c"][0], proto["c"][1]))
    phi0 = math.atan2(proto["c"][1] - cy, proto["c"][0] - cx)
    from shapely.geometry import Point
    shaped = affinity.translate(q, -proto["c"][0], -proto["c"][1])   # prototype about the origin, at angle phi0
    round_ = Point(0.0, 0.0).buffer(h_t / 2.0, quad_segs=16)        # fallback: round openings of the hole target
    r_in = float(shapely.maximum_inscribed_circle(inner, max(1e-6, math.sqrt(inner.area) / 400)).length)
    for q in (shaped, round_):
        ext = max(math.hypot(x, y) for x, y in q.exterior.coords)      # its radius about its own centroid
        r = r_in - ext - 1e-6                                          # as far out as the inner region allows
        for n in sorted({d for d in range(3, n0 + 1) if n0 % d == 0}, reverse=True):   # a ring is ≥ 3 openings
            if r <= ext + 0.5 * s_t:
                break
            holes = []
            for i in range(n):
                t = phi0 + 2.0 * math.pi * i / n
                hq = affinity.rotate(q, (t - phi0), origin=(0.0, 0.0), use_radians=True)
                holes.append(affinity.translate(hq, cx + r * math.cos(t), cy + r * math.sin(t)))
            if not all(inner.contains(h) for h in holes):
                continue
            if min(holes[i].distance(holes[(i + 1) % n]) for i in range(n)) < s_t:
                continue
            cen = _central_hole(det, h_t, s_t, inner)
            if cen is not None and min(cen.distance(h) for h in holes) >= s_t:
                holes.append(cen)
            return holes
    return []


def _central_hole(det: dict, h_t: float, s_t: float, inner):
    """v1.2: one opening at the pattern's centre — the pattern's own mean hole shape, sized so it is ≥ the hole
    target `h_t` wide — when it fits inside `inner`; None otherwise (a symmetric redesign of a pattern too small for
    one printable cell, instead of leaving openings that close in print)."""
    import shapely
    shape = det.get("shape")
    if shape is None and det.get("lattice_holes"):
        shape = mean_hole(det["lattice_holes"])
    if shape is None or not np.all(np.isfinite(shape)) or float(np.min(shape)) <= 0:
        return None
    proto = _hole_poly(shape, (0.0, 0.0), 1.0, 0.0)
    w0 = 2.0 * float(shapely.maximum_inscribed_circle(proto, max(1e-6, math.sqrt(proto.area) / 200)).length)
    if w0 <= 0:
        return None
    h = _hole_poly(shape, det["center"], h_t / w0, 0.0)
    if inner is not None and not inner.is_empty and inner.contains(h):
        return h
    from shapely.geometry import Point                # the pattern's hole shape does not fit: a round opening
    h = Point(det["center"]).buffer(h_t / 2.0, quad_segs=16)
    return h if (inner is not None and not inner.is_empty and inner.contains(h)) else None


def _ring_needs_scale(det: dict, h_t: float, s_t: float, band: float, inner) -> Optional[float]:
    """How much larger the body must be for one full ring of the pattern's order of printable openings (≥ 1)."""
    import shapely
    n0 = int(det.get("symmetry", 1) or 1)
    if n0 < 2 or inner is None or inner.is_empty:
        return None
    r_ring = (h_t + s_t) / (2.0 * math.sin(math.pi / n0))
    need = r_ring + h_t / 2.0 + band
    have = float(shapely.maximum_inscribed_circle(inner, max(1e-6, math.sqrt(inner.area) / 400)).length) + band
    return max(1.0, need / max(have, 1e-9))


def coarsen_section(section, L: float, c: float, variant: str, *, min_rings: int = 2,
                    margin_mm: Optional[float] = None, max_holes: Optional[int] = None) -> tuple[Any, dict]:
    """F2 on one section → (new section, report dict), body by body (each outer boundary with its holes — nine
    coasters in one file are nine patterns). See the module notes. `max_holes` caps the fine variant's holes in the
    section (shared by the bodies in proportion to their holes)."""
    import shapely
    polys = _polys(section)
    if len(polys) <= 1:
        return _coarsen_body(section, L, c, variant, min_rings=min_rings, margin_mm=margin_mm, max_holes=max_holes)
    nh = [len(P.interiors) for P in polys]
    tot = max(1, sum(nh))
    caps = [None if max_holes is None else max(MIN_HOLES, int(max_holes * n / tot)) for n in nh]
    res = [_coarsen_body(P, L, c, variant, min_rings=min_rings, margin_mm=margin_mm, max_holes=cap)
           for P, cap in zip(polys, caps)]
    reps = [r for _, r in res]
    if all(r.get("unchanged") for r in reps):
        main = dict(max(reps, key=lambda r: r.get("holes_before", 0)))
        main["holes_before"] = main["holes_after"] = sum(r.get("holes_before", 0) for r in reps)
        return section, main
    new = shapely.union_all([g for g, _ in res])
    main = dict(max(reps, key=lambda r: r.get("holes_before", 0)))
    main["holes_before"] = sum(r.get("holes_before", 0) for r in reps)
    main["holes_after"] = sum(r.get("holes_after", r.get("holes_before", 0)) for r in reps)
    main["bodies"] = [{k: r.get(k) for k in ("kind", "holes_before", "holes_after", "scale", "cell_before_um",
                                             "cell_after_um", "action")} for r in reps if r.get("holes_before")]
    capped = [r["capped"] for r in reps if r.get("capped")]
    if capped:
        main["capped"] = {"cells_uncapped": sum(cp["cells_uncapped"] for cp in capped),
                          "max_cells": sum(cp["max_cells"] for cp in capped)}
    notes = sorted({r["note"] for r in reps if r.get("note")})
    if notes:
        main["note"] = "; ".join(notes)
    return new, main


def _coarsen_body(section, L: float, c: float, variant: str, *, min_rings: int = 2,
                  margin_mm: Optional[float] = None, max_holes: Optional[int] = None) -> tuple[Any, dict]:
    """F2 on one body (a polygon with its holes)."""
    det = detect_pattern(section, L)
    rep = {"kind": det["kind"], "holes_before": det["holes"], "symmetry": det.get("symmetry", 1),
           "cell_before_um": round(det.get("a", 0.0) * 1000, 1)}
    if det["kind"] in ("none",):
        rep.update({"holes_after": det["holes"], "action": "no holes — unchanged", "unchanged": True})
        return section, rep
    if det["kind"] == "art" and det["holes"] < MIN_ART_HOLES:
        rep.update({"holes_after": det["holes"], "action": "no pattern of openings — unchanged", "unchanged": True})
        return section, rep
    if det["kind"] == "art":
        new, r3 = _art_section(section, L, c, margin_mm if margin_mm is not None else FINE_MARGIN_L * L)
        n_after = len(holes_of(new))
        rep.update({"holes_after": n_after, "action": "non-periodic: gaps opened to the clearance, thin strokes redrawn "
                                                     "at one bead, strokes closer than the clearance merged",
                    **{k: v for k, v in r3.items() if k != "action"}})
        return new, rep
    s0, h0, a = det["s0"], det["h0"], det["a"]
    if variant == "utilization":
        s_t = STRUT_BEADS["utilization"] * L
        h_t = c + UTIL_MARGIN_L * L
    else:
        s_t = STRUT_BEADS["fine"] * L
        h_t = c + (margin_mm if margin_mm is not None else FINE_MARGIN_L * L)
    band = max(BAND_BEADS[variant] * L, det["band0"])
    inner = _inner_region(det, band)
    W = _min_width(inner)
    cell0 = s0 + h0                                    # the local repeat across a strut and a hole
    f_print = (s_t + h_t) / max(cell0, 1e-9)           # the smallest scale at which struts AND holes reach target
    lattice = det["kind"] in ("hex", "square", "oblique") and det.get("shape") is not None
    rotational = det["kind"] == "rotational" and bool(det.get("rings"))
    ml = motif_lattice(det) if (variant == "fine" and det["holes"] >= MIN_LATTICE_HOLES) else None
    multi = ml is not None and len(ml["motif"]) >= 2      # several holes per cell (stars of slots, chevrons …)
    if variant == "fine" and (rotational or det["kind"] == "repeated" or multi):
        done = _fine_rotational(section, det, dict(rep), L, c, s_t, h_t, band, inner, f_print, max_holes, ml)
        if done is not None:
            return done                                 # more, smaller cells
        # no room for more cells: as before — the pattern scaled about its centre, holes re-sized to print
    if variant == "utilization":
        # fewer, larger cells: never finer than the original; the largest scale keeping ≥ min_rings rings of cells
        if lattice:
            f_rings = W / ((2 * min_rings + 1) * max(a, 1e-9))
        else:
            f_rings = _rings_scale(det, W, min_rings)
        f = max(1.0, f_print, f_rings)
        if f_rings < max(1.0, f_print):
            rep["note"] = (f"fewer than {min_rings} rings of cells fit at the printable size — the pattern keeps "
                           "its printable minimum")
    else:
        # the most cells that print: a one-hole lattice is re-tiled at the printable minimum (finer than the original
        # when it allows); any other pattern keeps at least its own size (scaling it down would empty its border)
        f = f_print if lattice else max(1.0, f_print)
        if not lattice and f_print < 1.0:
            rep["note"] = ("no room for more cells: the rings are already as close as they print — cell count kept"
                           if rotational else "cell count kept (the pattern is scaled about its centre, never shrunk)")
    lo, hi = (h_t - f * h0) / 2.0, (f * s0 - s_t) / 2.0  # hole offsets that meet the hole / strut targets
    if variant == "utilization" or lattice:
        delta = lo                                     # holes at the smallest that stays open → the most solid
    else:
        delta = min(max(0.0, lo), hi) if lo <= hi else lo   # the least change that prints (0 when it already does)
    retile = (lambda f_, d_, w_: _retile_lattice(det, f_, d_, inner)) if lattice else \
        (lambda f_, d_, w_: _retile_scaled(det, f_, d_, inner, w_))
    n_sym = int(det.get("symmetry", 1) or 1)
    tol_sym = 0.3 * max(f * a, 1e-9)
    holes_new = _symmetric_holes(retile(f, delta, 0.9 * h_t), det["center"], n_sym, tol_sym)
    if variant == "fine" and lattice and max_holes and len(holes_new) > max_holes:
        n_unc = len(holes_new)                         # the size cap (QA m10): larger cells until it fits
        f, holes_new = _cap_scale(lambda f_: retile(f_, (h_t - f_ * h0) / 2.0, 0.9 * h_t), f, holes_new, max_holes)
        delta = (h_t - f * h0) / 2.0
        rep["capped"] = {"cells_uncapped": n_unc, "max_cells": int(max_holes)}
    f_floor = f_print if (lattice and variant == "fine") else max(1.0, f_print)
    tries = 0
    while not holes_new and f > f_floor + 1e-9 and tries < 12:     # never zero holes: fewer rings, smaller cells
        f = max(f_floor, f / 1.25)
        delta = (h_t - f * h0) / 2.0
        holes_new = _symmetric_holes(retile(f, delta, 0.9 * h_t), det["center"], n_sym, 0.3 * max(f * a, 1e-9))
        tries += 1
    if not holes_new and not lattice:                  # v1.2: one symmetric ring of printable openings
        holes_new = _ring_of_openings(det, h_t, s_t, inner)
        if holes_new:
            rep["note"] = "too small to keep its rings at a printable size: one ring of printable openings"
    if not holes_new and not lattice:                  # the pattern cannot shrink further: keep the clipped holes
        holes_new = _symmetric_holes(retile(f, delta, 0.0), det["center"], n_sym, 0.3 * max(f * a, 1e-9))
        if holes_new:                                  # (v1.2: only a symmetric set, or one hole at the centre)
            rep["note"] = "holes kept below the opening width (they may close in print)"
    if not holes_new:                                  # v1.2: one centred opening rather than a lone off-centre one
        ch = _central_hole(det, h_t, s_t, inner)
        if ch is not None:
            holes_new = [ch]
            k_need = _ring_needs_scale(det, h_t, s_t, band, inner)
            rep["note"] = ("too small for a ring of printable cells: one opening at the centre"
                           + (f" (a full ring of {int(det.get('symmetry', 1))} needs the part ≈ {k_need:.2f}× larger)" if k_need else ""))
            rep["ring_needs_scale"] = k_need
    if not holes_new:                                  # nothing fits: the section is left as it was (never deleted)
        rep.update({"holes_after": det["holes"], "action": "no printable re-tiling fits — unchanged",
                    "note": "the pattern area is too small for one printable opening; left unchanged — its openings "
                            "close in print", "unchanged": True})
        return section, rep
    new = _rebuild(det, holes_new)
    chk = _check(holes_new, L)
    rep.update({"holes_after": len(holes_new) + len(det.get("other_holes", [])), "scale": round(f, 4),
                "cell_after_um": round(f * a * 1000, 1), "strut_target_um": round(s_t * 1000, 1),
                "hole_target_um": round(h_t * 1000, 1), "band_um": round(band * 1000, 1),
                "min_strut_um": None if chk["min_strut"] is None else round(chk["min_strut"] * 1000, 1),
                "min_hole_um": None if chk["min_hole"] is None else round(chk["min_hole"] * 1000, 1),
                "strut_before_um": round(s0 * 1000, 1), "hole_before_um": round(h0 * 1000, 1),
                "action": ("re-tiled" if lattice else "scaled about the centre") + f" ×{f:.2f}"})
    if holes_new:
        new_det_sym = _symmetry_order(np.array([[h.centroid.x, h.centroid.y] for h in holes_new]), det["center"],
                                      f * a)
        rep["symmetry_after"] = new_det_sym
    return new, rep


def _fine_rotational(section, det: dict, rep: dict, L: float, c: float, s_t: float, h_t: float, band: float, inner,
                     f_print: float, max_holes: Optional[int], ml: Optional[dict] = None) -> Optional[tuple[Any, dict]]:
    """"More, smaller cells" on a rotational pattern (QA M6): shrink to the printable minimum (g = f_print, never above
    1) and fill the freed border with rings of the outer motif (`_retile_rotational`); struts checked (g grows until
    the smallest strut is ≥ 0.9 × its target); capped at `max_holes` (g grows until it fits). None when that gives
    no more holes than the original (no room: the caller scales the pattern as before)."""
    s0, h0, a = det["s0"], det["h0"], det["a"]
    n_orig = det["holes"]
    # a tiling of a motif (the coasters: stars of slots, chevrons, asanoha) when the pattern has one, else rings

    def build(g: float):
        lo, hi = (h_t - g * h0) / 2.0, (g * s0 - s_t) / 2.0
        delta = min(max(0.0, lo), hi) if lo <= hi else lo
        if ml is not None:
            hs = _retile_motif(det, ml, g, delta, inner)
            return hs, max(0, len(hs) - n_orig), delta
        hs, added = _retile_rotational(det, g, delta, inner, 0.9 * h_t, 0.9 * s_t)   # … else rings of holes
        return hs, added, delta
    g = min(1.0, max(f_print, 1e-3))
    holes_new, added, delta = build(g)
    for _ in range(8):                                  # every strut prints
        chk = _check(holes_new, L)
        if not holes_new or chk["min_strut"] is None or chk["min_strut"] >= 0.9 * s_t or g >= 1.0:
            break
        g = min(1.0, g * 1.1)
        holes_new, added, delta = build(g)
    n_unc = len(holes_new)
    if max_holes and len(holes_new) > max_holes:        # the size cap (QA m10)
        g, _ = _cap_scale(lambda g_: build(g_)[0], g, holes_new, max_holes, f_max=1.0)
        holes_new, added, delta = build(g)
        rep["capped"] = {"cells_uncapped": n_unc, "max_cells": int(max_holes)}
    if len(holes_new) <= n_orig:
        return None                                     # no gain: the caller keeps the cell count (scaled pattern)
    new = _rebuild(det, holes_new)
    chk = _check(holes_new, L)
    rep.update({"holes_after": len(holes_new) + len(det.get("other_holes", [])), "scale": round(g, 4),
                "cell_after_um": round(g * a * 1000, 1), "strut_target_um": round(s_t * 1000, 1),
                "hole_target_um": round(h_t * 1000, 1), "band_um": round(band * 1000, 1),
                "min_strut_um": None if chk["min_strut"] is None else round(chk["min_strut"] * 1000, 1),
                "min_hole_um": None if chk["min_hole"] is None else round(chk["min_hole"] * 1000, 1),
                "strut_before_um": round(s0 * 1000, 1), "hole_before_um": round(h0 * 1000, 1),
                "holes_added": int(added), "method": "motif tiling" if ml is not None else "rings",
                "action": (f"motif tiling scaled ×{g:.2f} about the centre, extended to the border" if ml is not None
                           else f"shrunk about the centre ×{g:.2f}, {added} holes added in new rings")})
    rep["symmetry_after"] = _symmetry_order(np.array([[h.centroid.x, h.centroid.y] for h in holes_new]),
                                            det["center"], g * a)
    return new, rep


# --------------------------------------------------------------------------- #
# F3: thin strokes → one bead on their skeleton
# --------------------------------------------------------------------------- #
def _raster(geom, px: float):
    """Boolean mask of `geom` on a grid of pixel `px` (mm) + the grid origin."""
    import shapely
    x0, y0, x1, y1 = geom.bounds
    x0 -= 2 * px; y0 -= 2 * px; x1 += 2 * px; y1 += 2 * px
    nx = int(math.ceil((x1 - x0) / px)) + 1
    ny = int(math.ceil((y1 - y0) / px)) + 1
    xs = x0 + np.arange(nx) * px
    ys = y0 + np.arange(ny) * px
    X, Y = np.meshgrid(xs, ys)
    mask = shapely.contains_xy(geom, X.ravel(), Y.ravel()).reshape(ny, nx)
    return mask, x0, y0


def thin_skeleton(geom, L: float, *, px: Optional[float] = None) -> tuple[np.ndarray, float]:
    """Skeleton points (mm) of the parts of `geom` narrower than one bead L that run at least one bead long."""
    from scipy import ndimage
    from skimage.morphology import medial_axis
    if geom is None or geom.is_empty:
        return np.zeros((0, 2)), 0.0
    x0, y0, x1, y1 = geom.bounds
    px = px or L / RASTER_PER_L
    side = max(x1 - x0, y1 - y0) / px
    if side > RASTER_MAX_SIDE:
        px = max(x1 - x0, y1 - y0) / RASTER_MAX_SIDE
    mask, ox, oy = _raster(geom, px)
    if not mask.any():
        return np.zeros((0, 2)), px
    skel, dist = medial_axis(mask, return_distance=True, rng=0)   # v1.1: seeded, the same result every run (F9)
    width = 2.0 * dist * px                                # local width (mm) on the skeleton
    thin = skel & (width < L) & (width > 0)
    lab, n = ndimage.label(thin, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return np.zeros((0, 2)), px
    sizes = ndimage.sum(thin, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes * px >= L                              # at least one bead long
    sel = keep[lab]
    iy, ix = np.nonzero(sel)
    return np.column_stack([ox + ix * px, oy + iy * px]), px


def thicken_geom(geom, L: float, c: float) -> tuple[Any, dict]:
    """F3 on one section: thin strokes redrawn as a full bead on their skeleton, merged with neighbours closer than the
    clearance c. Returns (new geometry, {strokes, added_um2, merged_um2})."""
    import shapely
    from shapely.geometry import MultiPoint
    from scipy import ndimage
    pts, px = thin_skeleton(geom, L)
    if len(pts) == 0:
        return geom, {"strokes": 0, "added_um2": 0.0, "merged_um2": 0.0}
    beads = MultiPoint(pts).buffer(L / 2.0, quad_segs=4)
    new = shapely.union_all([geom, beads])
    n_strokes = len(_polys(beads))
    added = new.area - geom.area
    # strokes closer than the clearance merge (as they would in print): fill the gaps next to the redrawn strokes
    closed = new.buffer(c / 2.0, quad_segs=4).buffer(-c / 2.0, quad_segs=4)
    fill = closed.difference(new).intersection(beads.buffer(c, quad_segs=4))
    merged = 0.0
    if not fill.is_empty and fill.area > 0:
        new = shapely.union_all([new, fill])
        merged = fill.area
    new, restored = keep_openings(geom, new)                  # merging never closes an opening of the design
    return new, {"strokes": n_strokes, "added_um2": added * 1e6, "merged_um2": merged * 1e6, "restored": restored}


def keep_openings(original, new):
    """user/process rule for the pattern operators: an opening (a hole of the section) never disappears. Every hole of
    `original` that `new` filled is cut back in as it was (ours)."""
    import shapely
    lost = []
    for P in _polys(original):
        for ring in P.interiors:
            h = shapely.Polygon(ring)
            if h.area <= 0:
                continue
            q = h.representative_point()
            if new.contains(q):
                lost.append(h)
    if not lost:
        return new, 0
    return new.difference(shapely.union_all(lost)), len(lost)


def _art_section(section, L: float, c: float, margin: float) -> tuple[Any, dict]:
    """Non-periodic art (F2 fallback), per body: every opening narrower than c + margin is opened towards it — but
    never so far that a strut next to it drops below one bead; strokes narrower than one bead are drawn at one bead
    on their skeleton without closing any opening; nothing is merged across an opening. Openings are never lost."""
    import shapely
    from shapely.geometry import MultiPoint
    from shapely.strtree import STRtree
    target = c + margin
    out, n_opened, strokes = [], 0, 0
    for P in _polys(section):
        ext = shapely.Polygon(P.exterior)
        holes = [shapely.Polygon(r) for r in P.interiors if shapely.Polygon(r).area > 0]
        grown = []
        if holes:
            tree = STRtree(holes)
            for i, h in enumerate(holes):
                w = 2.0 * float(shapely.maximum_inscribed_circle(h, max(1e-5, math.sqrt(h.area) / 200)).length)
                near = [j for j in tree.query(h.buffer(target), predicate="intersects").tolist() if j != i]
                s_h = min([P.exterior.distance(h)] + [h.distance(holes[j]) for j in near])
                d = min(max(0.0, (target - w) / 2.0), max(0.0, (s_h - L) / 2.0))
                if d > 1e-9:
                    n_opened += 1
                    grown.append((h.buffer(d, quad_segs=6).intersection(ext), w))
                else:
                    grown.append((h, w))
        new = ext.difference(shapely.union_all([g for g, _ in grown])) if grown else ext
        pts, _ = thin_skeleton(new, L)
        if len(pts):
            beads = MultiPoint(pts).buffer(L / 2.0, quad_segs=4).intersection(ext)
            protect = [g.buffer(-0.25 * min(w, target), quad_segs=4) for g, w in grown]
            protect = [q for q in protect if not q.is_empty]
            if protect:
                beads = beads.difference(shapely.union_all(protect))
            strokes += len(_polys(beads))
            new = shapely.union_all([new, beads])
        new, _ = keep_openings(P, new)
        out.append(new)
    res = shapely.union_all(out) if out else section
    return res, {"strokes": strokes, "openings_widened": n_opened, "gap_opened_um": round(target * 1000, 1)}


def _opening_cores(stack: SectionStack, profile: Any, L: float) -> list:
    """Per layer (None = nothing there), the design's front / side see-through openings (`elements.openings`): each
    gap as a strip through the whole part (v1.1 F1).  F3 stays out of them: the strokes beside a window are drawn at
    one line away from it, and the slicer prints the thin edge on the window's side as it did on the original."""
    import shapely
    n = stack.n_layers
    out: list = [None] * n
    try:
        from .elements import openings
        from .stack import bounds_xy
        bb = bounds_xy(stack)
        if bb is None:
            return out
        x0, y0, x1, y1 = bb
        pad = 1.0
        strips: dict = {}
        for axis in (0, 1):
            for e in openings(stack, profile, axis):
                for k, iv in e.regions.items():
                    for a2, b2 in iv:
                        strips.setdefault(k, []).append(shapely.box(a2, y0 - pad, b2, y1 + pad) if axis == 0
                                                        else shapely.box(x0 - pad, a2, x1 + pad, b2))
        for k, ss in strips.items():
            if 0 <= k < n:
                out[k] = shapely.union_all(ss)
    except Exception:                                  # never fatal: F3 then works as in v1.0
        import logging
        logging.getLogger(__name__).debug("thicken_strokes: opening cores failed", exc_info=True)
    return out


def thicken_strokes(stack: SectionStack, profile: Any, *, intent: str = "preserve", cancel=None,
                    **opts: Any) -> tuple[SectionStack, OpReport]:
    """F3 (module notes). Pure. Identical sections are worked once."""
    L, c = _profile_numbers(stack, profile)
    cache: dict = {}
    out, strokes, merged_area = [], 0, 0.0
    layers_changed = 0
    cores = _opening_cores(stack, profile, L)
    kept_layers = 0
    for k, sec in enumerate(stack.sections):
        _cancelled(cancel)
        if sec is None or sec.is_empty:
            out.append(sec)
            continue
        key = _sig(sec)
        if key not in cache:
            cache[key] = thicken_geom(sec, L, c)
        new, r = cache[key]
        if r["strokes"] and cores[k] is not None:
            # v1.1 F1: neither a redrawn stroke nor the joining of close strokes enters a front / side see-through
            # opening of the design (a window between two thin posts): the slicer prints its edges as on the original
            import shapely
            extra = new.difference(sec)
            cut = extra.intersection(cores[k])
            if not cut.is_empty and cut.area > 0:
                kept_layers += 1
                from .stack import as_section, section_parts
                rest = extra.difference(cores[k])
                # only what still stands on its own stroke: a bead or a joining fill that the cut separated from the
                # section (a fragment beside the window) would print as a drop column of its own, jumping from layer to
                # layer (Benchy's cabin posts, ANGLE)
                mt = float(profile.min_trace_mm)
                keep = [q for q in section_parts(as_section(rest))
                        if q.area >= (0.5 * mt) ** 2 and q.buffer(1e-6).intersects(sec)]
                # snapped to a 0.1 nm grid: the strip's straight edges against the beads' arcs otherwise leave
                # nearly coincident segments that GEOS cannot node in the next operator (a TopologyException)
                new = as_section(shapely.set_precision(shapely.union_all([sec] + keep), 1e-7))
        if r["strokes"]:
            layers_changed += 1
            strokes = max(strokes, r["strokes"])
            merged_area += r["merged_um2"]
        out.append(new if r["strokes"] else sec)
    add, rem = _volumes(stack.sections, out, stack.layer_height_mm)
    rep = OpReport(op="thicken_strokes", params={"line_width_um": round(L * 1000, 2),
                                                 "clearance_um": round(c * 1000, 1), "intent": intent})
    if layers_changed:
        rep.summary = (f"{strokes} thin stroke(s) redrawn at one printed line ({L * 1000:.0f} µm) on "
                       f"{layers_changed} layer(s)")
        rep.details = ["strokes narrower than one printed line are drawn at its full width along their centre line — "
                       "nothing is removed",
                       f"strokes left closer than the gap that stays open ({c * 1000:.0f} µm) are joined into one"
                       + (f" ({merged_area:,.0f} µm² filled over all layers)" if merged_area else "")]
        if kept_layers:
            rep.details.append(f"never across a front / side see-through opening of the design (a window, a door): "
                               f"kept open on {kept_layers} layer(s); the strokes beside it are drawn at one line away from it")
    else:
        rep.summary = "No stroke thinner than one printed line — nothing to change"
    rep.added_mm3, rep.removed_mm3 = float(add), float(rem)
    rep.elements_before = {"thin_strokes": strokes}
    rep.elements_after = {"thin_strokes": 0, "strokes_redrawn": strokes}
    return _new_stack(stack, out, "thicken_strokes", rep.params), rep


def _same(a: Any, b: Any) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def _size_clause(name: str, before: Any, target: Any, minimum: Any, min_word: str, *, at_least: bool = False) -> str:
    """One "What changed" clause from the numbers that were measured (v1.1 fix round 2, parent — QA2 defect 13):
    "struts 12 → ≥ 30 µm (measured min 28 µm)"; a missing number is left out, never written as "—"; an unchanged
    size is said once; "" when nothing was measured."""
    ge = "≥ " if at_least else ""
    if before is not None and target is not None:
        s = f"{name} {before} µm (unchanged)" if _same(before, target) else f"{name} {before} → {ge}{target} µm"
    elif target is not None:
        s = f"{name} {ge}{target} µm"
    elif before is not None:
        s = f"{name} {before} µm"
    else:
        s = ""
    if minimum is not None:
        s = f"{s} ({min_word} {minimum} µm)" if s else f"{name}: {min_word} {minimum} µm"
    return s


def _symmetry_clause(before: Any, after: Any) -> str:
    """"symmetry order 6 → 3" only when it changed (an unchanged "1 → 1" says nothing)."""
    if before is None or after is None or _same(before, after):
        return ""
    return f"symmetry order {before} → {after}"


def lattice_coarsen(stack: SectionStack, profile: Any, *, intent: str = "preserve", variant: Optional[str] = None,
                    min_rings: int = 2, margin_um: Optional[float] = None, cancel=None,
                    **opts: Any) -> tuple[SectionStack, OpReport]:
    """F2 (module notes). `variant` "utilization" | "fine" (default: utilization for intent "solid", else fine).
    Pure. Identical sections are worked once."""
    variant = variant or ("utilization" if intent == "solid" else "fine")
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS} (got {variant!r})")
    L, c = _profile_numbers(stack, profile)
    margin = None if margin_um is None else float(margin_um) / 1000.0
    max_holes = None
    if variant == "fine":                               # the size cap (QA m10): ≤ MAX_FINE_FEATURES print features
        n_pat = sum(1 for sec in stack.sections if sec is not None and not sec.is_empty
                    and any(len(P.interiors) for P in _polys(sec)))
        max_holes = max(MIN_HOLES, int(MAX_FINE_FEATURES / (PATHS_PER_HOLE_LAYER * max(1, n_pat))))
    cache: dict = {}
    out, reps = [], []
    for sec in stack.sections:
        _cancelled(cancel)
        if sec is None or sec.is_empty:
            out.append(sec)
            continue
        key = _sig(sec)
        if key not in cache:
            g, r = coarsen_section(sec, L, c, variant, min_rings=min_rings, margin_mm=margin, max_holes=max_holes)
            cache[key] = (None if g is sec else g, r)    # None: unchanged
        new, r = cache[key]
        out.append(sec if new is None else new)
        reps.append(r)
    if all(o is s_ for o, s_ in zip(out, stack.sections)):
        rep0 = OpReport(op="lattice_coarsen", params={"variant": variant, "intent": intent},
                        summary="No pattern of openings to coarsen — nothing to change")
        main0 = max(reps, key=lambda r: r.get("holes_before", 0)) if reps else None
        if main0:
            rep0.elements_before = rep0.elements_after = {"holes": main0.get("holes_before", 0)}
        return stack, rep0                                 # unchanged: the very same stack
    add, rem = _volumes(stack.sections, out, stack.layer_height_mm)
    label = {"utilization": "fewer, larger cells (max infill)", "fine": "more, smaller cells (printing at scale)"}[variant]
    rep = OpReport(op="lattice_coarsen", params={"variant": variant, "intent": intent, "min_rings": int(min_rings),
                                                "line_width_um": round(L * 1000, 2),
                                                "clearance_um": round(c * 1000, 1)})
    rep.added_mm3, rep.removed_mm3 = float(add), float(rem)
    main = max(reps, key=lambda r: r.get("holes_before", 0)) if reps else None
    if main is None or main["kind"] == "none":
        rep.summary = "No pattern of holes found — nothing to change"
        return stack, rep                                  # unchanged: the very same stack
    rep.elements_before = {"holes": main["holes_before"], "symmetry": main.get("symmetry", 1),
                           "cell_um": main.get("cell_before_um")}
    rep.elements_after = {"holes": main.get("holes_after"), "symmetry": main.get("symmetry_after", main.get("symmetry", 1)),
                          "cell_um": main.get("cell_after_um", main.get("cell_before_um"))}
    rep.params.update({k: v for k, v in main.items() if k not in ("action",)})
    kind = {"hex": "hexagonal", "square": "square", "oblique": "oblique", "rotational": "rotational",
            "repeated": "repeated", "art": "free-form"}.get(main["kind"], main["kind"])
    if main["kind"] == "art":
        rep.summary = (f"Free-form pattern kept: gaps opened to {c * 1000 + (margin or FINE_MARGIN_L * L) * 1000:.0f} µm, "
                       f"thin strokes drawn at one line ({main['holes_before']} → {main['holes_after']} openings)")
    else:
        rep.summary = (f"{kind.capitalize()} pattern, {label}: {main['holes_before']} holes → {main['holes_after']}, "
                       f"cell {main.get('cell_before_um', 0):.0f} → {main.get('cell_after_um', 0):.0f} µm")
    # v1.1 fix round 2 (parent, after F4 — QA2 defect 13): no "—" placeholders and no unchanged "a → a" at the source
    # (the CLI summary JSON carried them): each number is said only when it was measured, a part with none is left out
    sizes = "; ".join(c for c in (_size_clause("struts", main.get("strut_before_um"), main.get("strut_target_um"),
                                                main.get("min_strut_um"), "measured min", at_least=True),
                                   _size_clause("holes", main.get("hole_before_um"), main.get("hole_target_um"),
                                                main.get("min_hole_um"), "min")) if c)
    rep.details = [d for d in (sizes,
                               "outline kept exactly" + (f"; a solid border of {main['band_um']} µm"
                                                         if main.get("band_um") is not None else ""),
                               _symmetry_clause(main.get("symmetry", 1),
                                                main.get("symmetry_after", main.get("symmetry", 1)))) if d]
    if main.get("note"):
        rep.warnings.append(main["note"])
    capped = [r["capped"] for r in reps if r.get("capped")]
    if capped:
        n_pat = sum(1 for r in reps if r.get("holes_after"))
        feats = int(PATHS_PER_HOLE_LAYER * sum(r.get("holes_after", 0) for r in reps))
        unc = max(cp["cells_uncapped"] for cp in capped)
        mx = max(cp["max_cells"] for cp in capped)
        t = getattr(profile, "shutter_cycle_s", None)
        tt = f", ≈ {feats * t / 3600:.1f} h of shutter cycles" if t else ""
        rep.params.update({"capped": True, "max_cells": mx, "cells_uncapped": unc, "features_est": feats,
                           "max_features": MAX_FINE_FEATURES})
        rep.summary += f" (capped: {unc} cells would print, at most {mx} keep the file ≤ {MAX_FINE_FEATURES:,} features)"
        rep.details.append(f"size cap: ≈ {feats:,} print features over {n_pat} layers (≈ {PATHS_PER_HOLE_LAYER:g} per "
                           f"hole and layer{tt}); uncapped {unc} cells per layer would be ≈ "
                           f"{int(PATHS_PER_HOLE_LAYER * unc * n_pat):,}")
        rep.warnings.append(f"fine pattern capped at {mx} cells per layer (≤ {MAX_FINE_FEATURES:,} print features); "
                            f"{unc} would print")
    return _new_stack(stack, out, "lattice_coarsen", {k: v for k, v in rep.params.items()
                                                      if isinstance(v, (str, int, float, bool))}), rep


register("lattice_coarsen", lattice_coarsen)
register("thicken_strokes", thicken_strokes)
