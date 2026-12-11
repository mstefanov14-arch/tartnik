"""
ajslice.slicer.fill — interior fill generators for "fill" polygons and thick walls.

* `spiral_fill`  Archimedean spiral (3°/segment bulge polyline, like
  generators.pad_2d) for near-circular regions, optionally with one concentric
  round hole.  Returns None when the shape does not qualify.
* `raster_fill`  boustrophedon raster at a given pitch and angle, clipped to the
  polygon inset by one pitch (the outline trace occupies that band).  Rows are
  chained into as few open polylines as possible ("zones").
* `concentric_fill`  contour-parallel rings for thick walls (2–4 droplets wide):
  rings at inset bead/2 + j·pitch (v1.6 D3: the printed line width's half), chained
  ring-to-ring into as few open polylines as possible (one per wall for a simple
  wall).  docs/classify_rules.md.
Pure functions on shapely polygons; all lengths in mm.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon

SPIRAL_STEP_DEG = 3.0
Pt = tuple[float, float]


def circularity(ring) -> float:
    """4πA/P² of a ring: 1 for a circle, 0.785 for a square."""
    p = Polygon(ring)
    return 4 * math.pi * p.area / (p.length ** 2) if p.length > 0 else 0.0


MRR_TIE_REL = 1e-9        # [ASSUMED] (ours): rectangle sides within 1e-9 relative are equal (scaling noise ~1e-16)


def _norm_dir_deg(a: float) -> float:
    """A row direction modulo 180°, in (−90°, 90°]."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a <= -90.0 else a


def mrr_angle_deg(poly: Polygon) -> float:
    """Raster row direction: the long side of the minimum rotated rectangle, as a direction in (−90°, 90°].

    v0.3 fix (blind 2.5): the old `argmax` over the four side lengths let 1-ulp noise choose — between the two
    equal long sides of any rectangle (θ or θ + 180°, which reverses the row order) and, on a square, between all
    four sides (0° / 90° / −90° / 180°).  The test plate's square base (layers 0–7) went 9 ↔ 3 fill paths for a
    < 1 ppm size change because of it.  Now: sides within MRR_TIE_REL of the longest tie, each is taken as a
    direction modulo 180°, and the one closest to the x axis wins (+ before − on an exact ±45° tie), rounded to
    1e-6° — the choice depends only on the shape (scale-invariant), never on rounding noise.  [ASSUMED] rule."""
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    if len(c) < 3:
        return 0.0
    d = c[1:] - c[:-1]
    lens = np.hypot(d[:, 0], d[:, 1])
    if not lens.max() > 0:
        return 0.0
    cand = np.nonzero(lens >= lens.max() * (1.0 - MRR_TIE_REL))[0]
    dirs = [round(_norm_dir_deg(math.degrees(math.atan2(d[i, 1], d[i, 0]))), 6) for i in cand]
    best = min(dirs, key=lambda a: (abs(a), -a))
    return 0.0 if best == 0 else float(best)


def is_near_circular(poly: Polygon, short: float, long_: float) -> bool:
    """area/bbox_area > 0.75, aspect < 1.2 and circularity > 0.85 (rejects squares)."""
    bbox_area = short * long_
    if bbox_area <= 0 or short <= 0:
        return False
    ext = Polygon(poly.exterior)
    return ext.area / bbox_area > 0.75 and long_ / short < 1.2 and circularity(poly.exterior) > 0.85


def spiral_fill(poly: Polygon, pitch: float, short: float, long_: float
                ) -> Optional[tuple[list[Pt], list[float]]]:
    """Inward Archimedean spiral (vertices, bulges) or None if not applicable.

    Starts one pitch inside the exterior's inscribed radius and stops one pitch
    outside a single concentric round hole (or at the centre)."""
    if not is_near_circular(poly, short, long_):
        return None
    ext = Polygon(poly.exterior)
    c = ext.centroid
    cx, cy = float(c.x), float(c.y)
    xy = np.asarray(poly.exterior.coords)
    r_out = float(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy).min()) - pitch
    r_in = 0.0
    if len(poly.interiors) == 1:
        h = poly.interiors[0]
        hc = Polygon(h).centroid
        if circularity(h) < 0.85 or math.hypot(hc.x - cx, hc.y - cy) > pitch:
            return None
        hxy = np.asarray(h.coords)
        r_in = float(np.hypot(hxy[:, 0] - cx, hxy[:, 1] - cy).max()) + pitch
    elif len(poly.interiors) > 1:
        return None
    per_rev = int(round(360.0 / SPIRAL_STEP_DEG))
    dr = pitch / per_rev
    r_stop = max(r_in, 2 * dr)
    if r_out - r_stop < pitch / 2:
        return None
    step = math.radians(SPIRAL_STEP_DEG)
    bulge = math.tan(step / 4.0)
    verts: list[Pt] = []
    r, th = r_out, 0.0
    while r > r_stop:
        verts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
        r -= dr
        th += step
    if len(verts) < 2:
        return None
    bulges = [bulge] * len(verts)
    bulges[-1] = 0.0
    return verts, bulges


def _row_segments(region, y: float, x0: float, x1: float, min_len: float) -> list[tuple[float, float]]:
    inter = LineString([(x0 - 1.0, y), (x1 + 1.0, y)]).intersection(region)
    segs = []
    parts = inter.geoms if hasattr(inter, "geoms") else [inter]
    for g in parts:
        if g.geom_type == "LineString" and g.length >= min_len:
            xs = [p[0] for p in g.coords]
            segs.append((min(xs), max(xs)))
    return sorted(segs)


def raster_fill(poly: Polygon, pitch: float, angle_deg: float, droplet_mm: float) -> list[list[Pt]]:
    """Boustrophedon raster, returned as a list of open polylines (one per zone).

    Rows run along `angle_deg`; a row segment is appended to an open polyline
    when the straight connector from the polyline's last vertex to the segment's
    entry point lies inside `poly` (so the nozzle never crosses a hole or a gap).
    A convex region therefore yields exactly ONE polyline; each hole or
    concavity that splits a row starts an extra zone."""
    region = poly.buffer(-pitch)
    if region.is_empty:
        return []
    rot = affinity.rotate(region, -angle_deg, origin=(0, 0))
    prot = affinity.rotate(poly, -angle_deg, origin=(0, 0))
    shapely.prepare(prot)
    minx, miny, maxx, maxy = rot.bounds
    ys = np.arange(miny + 0.05 * pitch, maxy, pitch)
    open_paths: list[dict] = []
    done: list[list[Pt]] = []
    for i, y in enumerate(ys):
        y = float(y)
        segs = _row_segments(rot, y, minx, maxx, droplet_mm / 10)
        rev = bool(i % 2)
        claimed: set[int] = set()
        nxt: list[dict] = []
        for op in open_paths:
            best = None
            for j, (xa, xb) in enumerate(segs):
                if j in claimed or xb < op["x0"] or xa > op["x1"]:
                    continue
                conn = LineString([op["v"][-1], (xb if rev else xa, y)])
                if conn.length > 1e-9 and not prot.contains(conn):
                    continue
                if best is None or conn.length < best[0]:
                    best = (conn.length, j)
            if best is None:
                done.append(op["v"])
                continue
            j = best[1]
            claimed.add(j)
            xa, xb = segs[j]
            op["v"] += [(xb if rev else xa, y), (xa if rev else xb, y)]
            op["x0"], op["x1"] = xa, xb
            nxt.append(op)
        for j, (xa, xb) in enumerate(segs):
            if j not in claimed:
                nxt.append({"v": [(xb if rev else xa, y), (xa if rev else xb, y)], "x0": xa, "x1": xb})
        open_paths = nxt
    done.extend(op["v"] for op in open_paths)
    out = []
    for v in done:
        back = affinity.rotate(LineString(v), angle_deg, origin=(0, 0))
        out.append([(float(x), float(y)) for x, y in back.coords])
    return out


def _inset_rings(poly: Polygon, first_inset: float, pitch: float, tol: float, max_rings: int = 400
                 ) -> list[np.ndarray]:
    """Closed rings (open coordinate arrays, no repeated end) of poly.buffer(-(first_inset + j·pitch)),
    j = 0, 1, … until the inset is empty.  Outermost level first."""
    rings: list[np.ndarray] = []
    j = 0
    while len(rings) < max_rings:
        core = poly.buffer(-(first_inset + j * pitch))
        if core.is_empty:
            break
        parts = list(core.geoms) if core.geom_type == "MultiPolygon" else [core]
        for p in parts:
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            ps = p.simplify(tol, preserve_topology=True)
            if ps.is_empty or ps.geom_type != "Polygon":
                ps = p
            for ring in [ps.exterior, *ps.interiors]:
                c = np.asarray(ring.coords)[:-1]
                if len(c) >= 3:
                    rings.append(c)
        j += 1
    return rings


def concentric_fill(poly: Polygon, bead_mm: float, pitch_mm: float, tol_mm: float,
                    max_connector_mm: Optional[float] = None) -> list[tuple[list[Pt], bool]]:
    """Thick-wall deposit: contour-parallel rings chained into polylines.

    Ring j is the boundary of ``poly.buffer(-(bead/2 + j·pitch))``, `bead_mm` = the printed width of one bead (v1.6
    D3, process rule: the line width; it was the droplet while a bead was one droplet wide — a 55 µm bead then stood
    12.5 µm outside the contour on each side): the outermost bead's edge sits on the design contour and
    neighbouring rings are one fill pitch apart (same spacing as `raster_fill`).
    Rings are chained greedily: after a full loop the nozzle steps to the NEAREST vertex of the nearest
    remaining ring when that straight connector lies inside `poly` and is ≤ `max_connector_mm`
    (default 2·pitch); otherwise a new polyline starts.  Returns ``[(vertices, closed)]`` — a lone
    ring is returned closed (one closed LWPOLYLINE), a chain is open and repeats each ring's start
    vertex to close its loop.  [ASSUMED] rule, see docs/classify_rules.md.
    """
    max_conn = 2.0 * pitch_mm if max_connector_mm is None else max_connector_mm
    rings = _inset_rings(poly, bead_mm / 2.0, pitch_mm, tol_mm)
    if not rings:
        return []
    prep = poly.buffer(1e-9)
    shapely.prepare(prep)
    tree = shapely.STRtree([LineString(np.vstack([r, r[:1]])) for r in rings])
    remaining = set(range(len(rings)))
    out: list[tuple[list[Pt], bool]] = []
    while remaining:
        cur = min(remaining)
        remaining.discard(cur)
        chain = [rings[cur]]
        start = rings[cur][0]
        while remaining:
            cand = [int(i) for i in tree.query(shapely.points(start).buffer(max_conn)) if int(i) in remaining]
            best = None
            for i in cand:
                d = np.hypot(rings[i][:, 0] - start[0], rings[i][:, 1] - start[1])
                j = int(np.argmin(d))
                if d[j] <= max_conn and (best is None or d[j] < best[0]):
                    if d[j] < 1e-12 or prep.contains(LineString([start, rings[i][j]])):
                        best = (float(d[j]), i, j)
            if best is None:
                break
            _, i, j = best
            remaining.discard(i)
            r = np.roll(rings[i], -j, axis=0)
            chain.append(r)
            start = r[0]
        if len(chain) == 1:
            out.append(([(float(x), float(y)) for x, y in chain[0]], True))
        else:
            verts: list[Pt] = []
            for r in chain:
                verts.extend((float(x), float(y)) for x, y in np.vstack([r, r[:1]]))
            out.append((verts, False))
    return out
