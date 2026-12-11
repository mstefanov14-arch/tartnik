"""
ajslice.optimize.hold — do the bodies of a design hold together?  (v1.1.1 FIX11; process rule: "the mantas
articulation is not attached")

A print-in-place joint only works when its two parts cannot come apart.  This module answers, for bodies given as
layer sections (`SectionStack` layers, mm), which straight-line escapes each body has: a translation that takes it out
of the design without touching another body.  Rotations are not tried (a joint is meant to turn); every straight line is
a way off.  The substrate is not counted: once the print is off the substrate, a part that can drop out downward is
loose.

Method (ours):
1. **Raster.**  Every body is rastered layer by layer on one XY grid (`pitch_mm`, default the larger XY extent / 480,
   ≥ 2 µm; ≈ 8 µm on user/process manta at 500 µm tall — the parent's test used ≈ 10 µm).  A voxel is a pixel of a layer.
2. **Boundary voxels.**  Only the voxels with an empty neighbour (26-connected, within the body) can be where a body
   first meets a straight line through it, so only those are kept (≈ 7 % of the manta's voxels).
3. **Directions.**  `DIRECTIONS`: straight up and down; 16 in-plane directions (every 22.5°); 8 azimuths at 30°, 45° and
   60° above and below the plane — 66 in all.
3b. **The pair's own directions** (v1.7 work-package; blind QA wave 3, L-3: a peg in a bore whose axis leans 72° from the plate
   read locked, none of the 66 runs along the bore; process rule: a part that can leave in one direction is
   "separate parts").  A pair the 66 leave locked also tries the directions its two parts give (`own_candidates`):
   the gap's normals — from each boundary voxel of either part within HOLD_OWN_BAND × the closest gap of the other to
   its nearest voxel there — and from them the axis of least spread (a bore's or a slot's axis; both senses), the
   next one (a flat face's second; both senses) and straight away from the other part (minus the mean normal): at
   most 5.  When none is free and the nearest meets the other part on at most HOLD_REFINE_SHARE of its lines, a ring
   of HOLD_REFINE_RING directions at each of HOLD_REFINE_DEG around it: at most 21 per pair.  Each is judged by the
   rule of step 4, binned on the vertical plane across it when it climbs less than one layer per pixel (as the
   in-plane ones; the base-plane binning lets a near-flat line skip a wall between two layers).  Only the pairs'
   records change (the per-body ``held`` stays on the 66); by default only when every pair is read — how the ORIGINAL
   is read (`joints.py`, `pins.py`, `candidates.original_held`) — and not in a design's checks, which name
   their pairs (the hold gate, the joint trials) and keep the 66.  Names: "up 72.0° toward 20.0°" (`direction_name`).
   Cost (ours, 2026-11-16): 5 directions per locked pair on every link fixture (21 where refined); the star of
   test_v131_pins (5 parts, 4 locked pairs) 1.16 → 1.54 s, about 0.1 s a locked pair at the link fixtures' sizes;
   SYNTH_v160_chain3 at its 24.4 mm native height (12,200 layers) 44 → 68 s.
4. **Blocked.**  For a direction d every voxel lies on a line along d (in-plane: the same layer and the same lateral
   bin of one pixel; otherwise the bin where the line crosses the substrate plane).  Body B moving along d is blocked by
   body O when, on some line, O lies further along d than B's first voxel — then B meets O.  Per line only B's least
   and O's greatest position matter: one pass over the boundary voxels per direction, for every pair at once.
5. **Results.**  Per body against all the others: held (no free direction) or its free directions.  Per pair (a link):
   ``locked`` (no straight escape between the two), ``hooked`` (only one vertical way off: every free direction leads
   up, or every one leads down — a hook from below holds sideways and one vertical way, process rule) or
   ``loose`` (a sideways way off, or both up and down).
A direction is free only when no line along it meets the other body: within one pixel (a lateral tolerance of one
pitch) the check calls a body blocked, so a slot narrower than a pixel is not a way out.  Runs in a few seconds on the
manta (ours: 6 bodies, 250 layers, ≈ 3 s).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from ..progress import poll

#: the pixel is the larger XY extent / this, but at least HOLD_MIN_PITCH_MM (ours)
HOLD_PIXELS_ACROSS = 480
HOLD_MIN_PITCH_MM = 0.002
#: bodies below this share of the largest body's volume are crumbs, not parts (the parent's test: 0.2 %) (ours)
HOLD_MIN_SHARE = 0.002
#: up to this many (body, line) cells the lines are indexed directly, else numbered (memory: 16 bytes a cell) (ours)
HOLD_DENSE_MAX = 6_000_000


def _directions() -> list[tuple[str, tuple[float, float, float]]]:
    out = [("up", (0.0, 0.0, 1.0)), ("down", (0.0, 0.0, -1.0))]
    for a in range(16):
        th = math.radians(22.5 * a)
        out.append((f"in-plane {22.5 * a:g}°", (math.cos(th), math.sin(th), 0.0)))
    for e in (30.0, 45.0, 60.0):
        for sgn in (1.0, -1.0):
            ce, se = math.cos(math.radians(e)), sgn * math.sin(math.radians(e))
            for a in range(8):
                th = math.radians(45.0 * a)
                out.append((f"{'up' if sgn > 0 else 'down'} {e:g}° toward {45 * a:g}°",
                            (ce * math.cos(th), ce * math.sin(th), se)))
    return out


#: (name, unit vector) — up, down, 16 in-plane, 8 azimuths at ±30°, ±45°, ±60° (66) (ours)
DIRECTIONS = _directions()
_DIRS = dict(DIRECTIONS)

# v1.7 work-package (step 3b): the directions a pair's own parts give.  They only propose directions; a direction is free by
# the same rule as the 66 (no line along it meets the other part).
#: the gap band: the voxels of one part within this × the closest gap of the other are where the parts face each
#: other (at least two pixels or layers more than the closest gap) (ours) [ASSUMED]
HOLD_OWN_BAND = 2.0
#: the gap's normals are taken from at most this many voxels of each part (evenly; enough for their spread) (ours)
#: [ASSUMED]
HOLD_OWN_SAMPLES = 4000
#: when no candidate frees the part and the nearest meets the other part on at most this share of its lines (QA's
#: bore 8° off its axis: 0.3 %; the sweep's peg with a head wider than the bore: 7.6 % at best — ours) … [ASSUMED]
HOLD_REFINE_SHARE = 0.01
#: … a ring of this many directions around it … (ours) [ASSUMED]
HOLD_REFINE_RING = 8
#: … at each of these angles from it (°) (ours) [ASSUMED]
HOLD_REFINE_DEG = (2.0, 4.0)
#: a candidate within this angle of one already tried is not tried again (°) (ours) [ASSUMED]
HOLD_OWN_SAME_DEG = 0.5

#: the in-plane azimuths' plain names (degrees counter-clockwise from +x)
_AZ_WORDS = {0: "+x", 45: "+x+y", 90: "+y", 135: "−x+y", 180: "−x", 225: "−x−y", 270: "−y", 315: "+x−y"}


@dataclass
class HoldResult:
    """per body: held / its free directions; per pair (a, b), a < b: the directions a can leave b by (b leaves a by the
    opposite ones) and the level — "locked", "hooked" (with ``lifts``: "up" = a lifts off b upward, "down" = a drops
    away below b) or "loose"."""
    bodies: list = field(default_factory=list)          # [{"held": bool, "free": [names]}]
    pairs: dict = field(default_factory=dict)           # {(a, b): {"level", "free", "lifts"}}
    pitch_mm: float = 0.0
    seconds: float = 0.0
    n_directions: int = len(DIRECTIONS)
    own_directions: dict = field(default_factory=dict)  # {(a, b): own directions tried} (step 3b)

    @property
    def n_held(self) -> int:
        return sum(1 for b in self.bodies if b["held"])

    def pair(self, a: int, b: int) -> Optional[dict]:
        """The pair's record with a's free directions (relative to b), whichever order it was computed in."""
        if (a, b) in self.pairs:
            return self.pairs[(a, b)]
        r = self.pairs.get((b, a))
        if r is None:
            return None
        lifts = {"up": "down", "down": "up"}.get(r.get("lifts"), r.get("lifts"))
        return {"level": r["level"], "free": [_opposite(x) for x in r["free"]], "lifts": lifts}


def _opposite(name: str) -> str:
    vec = _DIRS.get(name)
    if vec is None:                                    # (a pair's own direction, step 3b)
        v = direction_vector(name)
        return direction_name((-v[0], -v[1], -v[2]))
    neg = (-vec[0], -vec[1], -vec[2])
    for nm, v in DIRECTIONS:
        if all(abs(p - q) < 1e-9 for p, q in zip(v, neg)):
            return nm
    return name


def default_pitch_mm(bounds: tuple) -> float:
    x0, y0, x1, y1 = bounds
    return max(HOLD_MIN_PITCH_MM, max(x1 - x0, y1 - y0) / HOLD_PIXELS_ACROSS)


def _bounds(bodies: Sequence[Sequence]) -> Optional[tuple]:
    bb = []
    for b in bodies:
        for s in b:
            if s is not None and not s.is_empty:
                bb.append(s.bounds)
    if not bb:
        return None
    a = np.asarray(bb)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 2].max()), float(a[:, 3].max())


def boundary_voxels(secs: Sequence, x0: float, y0: float, pitch: float, cancel=None) -> np.ndarray:
    """(N, 3) int32 voxel indices (k, iy, ix) of a body's boundary voxels on the grid (x0, y0, pitch) — the pixels whose
    centres lie in the body's section on layer k and that have an empty neighbour among the 26 around them."""
    from scipy import ndimage
    from .stack import raster_section
    idx = [k for k, s in enumerate(secs) if s is not None and not s.is_empty]
    if not idx:
        return np.zeros((0, 3), dtype=np.int32)
    bx = np.asarray([secs[k].bounds for k in idx])
    i0 = max(0, int(math.floor((bx[:, 0].min() - x0) / pitch)) - 2)
    j0 = max(0, int(math.floor((bx[:, 1].min() - y0) / pitch)) - 2)
    i1 = int(math.ceil((bx[:, 2].max() - x0) / pitch)) + 3
    j1 = int(math.ceil((bx[:, 3].max() - y0) / pitch)) + 3
    k0, k1 = idx[0], idx[-1] + 1
    W, H = i1 - i0, j1 - j0
    masks = np.zeros((k1 - k0 + 2, H, W), dtype=bool)
    prev_obj, prev_mask = None, None
    for k in range(k0, k1):
        s = secs[k]
        if s is None or s.is_empty:
            continue
        poll()  # a stop point per unit: the user's stop only
        if (k - k0) % 32 == 0 and cancel is not None:
            from .skeleton import _cancelled
            _cancelled(cancel, "hold check")
        if s is prev_obj:
            masks[k - k0 + 1] = prev_mask
            continue
        m = raster_section(s, x0 + i0 * pitch, y0 + j0 * pitch, pitch, (H, W))
        masks[k - k0 + 1] = m
        prev_obj, prev_mask = s, m
    er = ndimage.binary_erosion(masks, structure=np.ones((1, 3, 3), dtype=bool), border_value=0)
    interior = er[:-2] & er[1:-1] & er[2:]
    kk, jj, ii = np.nonzero(masks[1:-1] & ~interior)
    return np.column_stack([kk + k0, jj + j0, ii + i0]).astype(np.int32)


def _blocked(X, Y, Z, K, owner, have, nb: int, vec, p: float, h: float, own: bool = False,
             counts: bool = False) -> np.ndarray:
    """(nb, nb) bool: [b, o] — body b moving along ``vec`` meets body o (module doc, step 4).  ``own`` (a pair's own
    direction, step 3b): a direction that climbs less than one layer per pixel is binned like the in-plane ones — on
    the vertical plane across it (the layer where the line meets that plane, and the lateral pixel), so a line still
    meets every pixel it passes; the 66 keep the binning they had.  ``counts``: (nb, nb) int — on how many of b's
    lines o lies ahead (0 where b is free of o); [b, b] holds how many lines b has."""
    dx, dy, dz = vec
    out = np.zeros((nb, nb), dtype=np.int64 if counts else bool)
    flat_ = abs(dz) < 1e-12
    if own and not flat_ and h * math.hypot(dx, dy) > p * abs(dz):
        ch = math.hypot(dx, dy)
        ux, uy = dx / ch, dy / ch
        along = X * ux + Y * uy
        a_ = np.floor((Z - along * (dz / ch)) / h).astype(np.int64)
        b_ = np.floor((-X * uy + Y * ux) / p + 0.5).astype(np.int64)
    elif flat_:
        along = X * dx + Y * dy
        perp = np.floor((-X * dy + Y * dx) / p + 0.5).astype(np.int64)
        a_, b_ = K, perp
    else:
        t = Z / dz
        along = t
        a_ = np.floor((X - t * dx) / p + 0.5).astype(np.int64)
        b_ = np.floor((Y - t * dy) / p + 0.5).astype(np.int64)
    if len(a_) == 0:
        return out
    a_ = a_ - a_.min()
    b_ = b_ - b_.min()
    span_b = int(b_.max()) + 1
    key = a_ * span_b + b_
    nk = int(key.max()) + 1
    if nk * nb > HOLD_DENSE_MAX:                       # (a sparse key space: number the lines in use)
        _, key = np.unique(key, return_inverse=True)
        nk = int(key.max()) + 1
    flat = owner * nk + key
    mins = np.full(nb * nk, np.inf)
    maxs = np.full(nb * nk, -np.inf)
    np.minimum.at(mins, flat, along)
    np.maximum.at(maxs, flat, along)
    mins = mins.reshape(nb, nk)
    maxs = maxs.reshape(nb, nk)
    eps = 1e-9
    for b in range(nb):
        if not have[b]:
            continue
        ib = np.flatnonzero(np.isfinite(mins[b]))
        if len(ib) == 0:
            continue
        ahead = maxs[:, ib] > mins[b, ib][None, :] + eps
        hit = ahead.sum(axis=1) if counts else ahead.any(axis=1)
        hit[b] = len(ib) if counts else 0
        out[b] = hit
    return out


def _unit(v) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return None if not math.isfinite(n) or n < 1e-12 else v / n


def _near_cells(P: np.ndarray, Q: np.ndarray, c: float) -> np.ndarray:
    """Which points of P lie in a cell (size c) that holds a point of Q or touches one that does (26 around)."""
    from scipy import ndimage
    lo = np.minimum(P.min(axis=0), Q.min(axis=0))
    iP = np.floor((P - lo) / c).astype(np.int64)
    iQ = np.floor((Q - lo) / c).astype(np.int64)
    dims = np.maximum(iP.max(axis=0), iQ.max(axis=0)) + 1
    occ = np.zeros(tuple(int(x) for x in dims), dtype=bool)
    occ[iQ[:, 0], iQ[:, 1], iQ[:, 2]] = True
    occ = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), dtype=bool))
    return occ[iP[:, 0], iP[:, 1], iP[:, 2]]


def own_candidates(Pa: np.ndarray, Pb: np.ndarray, p: float, h: float) -> list:
    """The directions a pair's own two parts give (module doc, step 3b), for a moving off b: ``Pa`` / ``Pb`` the
    boundary voxels' centres (mm).  Across the gap: from each voxel of either part within the gap band of the other
    (HOLD_OWN_BAND × the closest gap, at least two pixels or layers more than it; at most HOLD_OWN_SAMPLES voxels of
    each part near the other, evenly taken) to its nearest voxel of the other part, as a unit vector — the gap's
    normals.  A part slides along a bore, a slot or a face where it keeps clear of
    every normal: the axis of least spread of the normals (both senses) and the next one (a flat face has two),
    straight away from the other part (minus the mean normal).  (The line between the parts' centres was tried too and
    freed nothing the others did not: on QA's model it lies 61° off the bore — work-package, ours.)"""
    from scipy.spatial import cKDTree
    if len(Pa) == 0 or len(Pb) == 0:
        return []
    # (only the voxels near the other part are searched: cells of size c, a voxel kept when its cell or one of the 26
    #  around it holds the other part — every voxel within c of it; c grows until it covers the band)
    span = float(max((np.max(np.vstack([Pa.max(axis=0), Pb.max(axis=0)]), axis=0) -
                      np.min(np.vstack([Pa.min(axis=0), Pb.min(axis=0)]), axis=0)).max(), p))
    c = 4.0 * max(p, h)
    while True:
        ma, mb = _near_cells(Pa, Pb, c), _near_cells(Pb, Pa, c)
        if ma.any() and mb.any():
            Qa, Qb = Pa[ma], Pb[mb]
            # (the normals from at most HOLD_OWN_SAMPLES voxels of each side, evenly taken; to the other's nearest)
            Qa_ = Qa[::max(1, -(-len(Qa) // HOLD_OWN_SAMPLES))]
            Qb_ = Qb[::max(1, -(-len(Qb) // HOLD_OWN_SAMPLES))]
            da, ia = cKDTree(Qb).query(Qa_)
            db, ib = cKDTree(Qa).query(Qb_)
            dmin = float(min(da.min(), db.min()))
            band = max(HOLD_OWN_BAND * dmin, dmin + 2.0 * max(p, h))
            if dmin <= c and band <= c:
                break
            c = max(band, 2.0 * c) if dmin > c else band
        elif c > 2.0 * span:
            return []
        else:
            c *= 2.0
    sa, sb = da <= band, db <= band
    v = np.concatenate([Qb[ia[sa]] - Qa_[sa], Qb_[sb] - Qa[ib[sb]]])
    n = np.linalg.norm(v, axis=1)
    v = v[n > 1e-12] / n[n > 1e-12, None]
    out = []
    if len(v) >= 3:
        _w, V = np.linalg.eigh(v.T @ v / len(v))
        out += [V[:, 0], -V[:, 0], V[:, 1], -V[:, 1]]
    if len(v):
        out.append(-v.mean(axis=0))
    return [u for u in (_unit(x) for x in out) if u is not None]


def _own_free(X, Y, Z, K, owner, a: int, b: int, p: float, h: float, cancel=None) -> tuple[list, int]:
    """(a's own free directions relative to b by name, the number tried) — module doc, step 3b: the pair's own
    candidates; when none is free and the one that comes nearest (fewest lines of a that meet b) meets b on at most
    HOLD_REFINE_SHARE of a's lines, a ring of HOLD_REFINE_RING directions around it at each of HOLD_REFINE_DEG.  Free
    by the same rule as the 66 (no line meets b)."""
    m = (owner == a) | (owner == b)
    Xs, Ys, Zs, Ks = X[m], Y[m], Z[m], K[m]
    ow = (owner[m] == b).astype(np.int64)            # a → 0, b → 1
    P = np.column_stack([Xs, Ys, Zs])
    cands = own_candidates(P[ow == 0], P[ow == 1], p, h)
    tried, free, best = [], [], None

    def hits(u) -> tuple[int, int]:
        tried.append(u)
        c_ = _blocked(Xs, Ys, Zs, Ks, ow, [True, True], 2, tuple(float(x) for x in u), p, h, own=True, counts=True)
        return int(c_[0, 1]), int(c_[0, 0])
    for u in cands:
        if cancel is not None:
            from .skeleton import _cancelled
            _cancelled(cancel, "hold check")
        if any(float(np.dot(u, t)) > math.cos(math.radians(HOLD_OWN_SAME_DEG)) for t in tried):
            continue
        n_, lines = hits(u)
        if n_ == 0:
            free.append(u)
        elif best is None or n_ < best[0]:
            best = (n_, u, lines)
    if not free and best is not None and best[0] <= HOLD_REFINE_SHARE * best[2]:
        u0 = best[1]
        e1 = _unit(np.cross(u0, [0.0, 0.0, 1.0] if abs(u0[2]) < 0.9 else [1.0, 0.0, 0.0]))
        e2 = np.cross(u0, e1)
        for deg in HOLD_REFINE_DEG:
            r = math.radians(deg)
            for i in range(HOLD_REFINE_RING):
                th = 2.0 * math.pi * i / HOLD_REFINE_RING
                u = _unit(math.cos(r) * u0 + math.sin(r) * (math.cos(th) * e1 + math.sin(th) * e2))
                if hits(u)[0] == 0:
                    free.append(u)
    names = []
    for u in free:
        nm = direction_name(u)
        if nm not in names:
            names.append(nm)
    return names, len(tried)


def direction_name(u) -> str:
    """A direction's name: one of the 66 when it is one, else "up 72.0° toward 20.0°" / "in-plane 37.5°" (degrees
    above the plane, azimuth counter-clockwise from +x; one decimal)."""
    x, y, z = (float(v) for v in u)
    for nm, v in DIRECTIONS:
        if abs(v[0] - x) < 1e-9 and abs(v[1] - y) < 1e-9 and abs(v[2] - z) < 1e-9:
            return nm
    el = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    az = math.degrees(math.atan2(y, x)) % 360.0
    if round(az, 1) >= 360.0:
        az = 0.0
    if round(abs(el), 1) >= 90.0:
        return "up" if el > 0 else "down"
    if round(abs(el), 1) == 0.0:
        return f"in-plane {az:.1f}°"
    return f"{'up' if el > 0 else 'down'} {abs(el):.1f}° toward {az:.1f}°"


def direction_vector(name: str) -> tuple[float, float, float]:
    """The unit vector of a direction's name (one of the 66, or a name `direction_name` made)."""
    v = _DIRS.get(name)
    if v is not None:
        return v
    w = name.replace("°", "").split()
    if w[0] == "in-plane":
        az = math.radians(float(w[1]))
        return (math.cos(az), math.sin(az), 0.0)
    el = math.radians(float(w[1])) * (1.0 if w[0] == "up" else -1.0)
    az = math.radians(float(w[3]))
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def hold_check(bodies: Sequence[Sequence], layer_height_mm: float, *, pitch_mm: Optional[float] = None,
               pairs: Optional[Sequence[tuple[int, int]]] = None, cancel=None,
               own_directions: Optional[bool] = None) -> HoldResult:
    """Which straight-line escapes each body has (module doc).  ``bodies``: per body, its section on every layer (the
    same layer grid for all; EMPTY / None where it has none).  ``pairs``: the (a, b) pairs to report (default: every
    pair that blocks one another in some direction).  Bodies with no material are reported held with no direction.
    ``own_directions`` (step 3b): a pair the 66 leave locked also tries the directions its own two parts give; by
    default on when every pair is read (``pairs`` None — how the ORIGINAL is read) and off when the caller names its
    pairs (a design's own checks)."""
    t0 = time.perf_counter()
    use_own = (pairs is None) if own_directions is None else bool(own_directions)
    nb = len(bodies)
    res = HoldResult()
    bb = _bounds(bodies)
    if bb is None or nb == 0:
        res.bodies = [{"held": True, "free": []} for _ in range(nb)]
        return res
    p = float(pitch_mm) if pitch_mm else default_pitch_mm(bb)
    res.pitch_mm = p
    x0, y0 = bb[0] - 3 * p, bb[1] - 3 * p
    h = float(layer_height_mm)
    pts = [boundary_voxels(b, x0, y0, p, cancel=cancel) for b in bodies]
    have = [len(q) > 0 for q in pts]
    allp = np.concatenate([q for q in pts if len(q)]) if any(have) else np.zeros((0, 3), np.int32)
    owner = np.concatenate([np.full(len(q), i, dtype=np.int64) for i, q in enumerate(pts) if len(q)]) \
        if any(have) else np.zeros(0, np.int64)
    X = (allp[:, 2].astype(np.float64) + 0.5) * p
    Y = (allp[:, 1].astype(np.float64) + 0.5) * p
    Z = (allp[:, 0].astype(np.float64) + 0.5) * h
    K = allp[:, 0].astype(np.int64)
    ndir = len(DIRECTIONS)
    blocked = np.zeros((nb, nb, ndir), dtype=bool)          # blocked[b, o, d]: b moving along d meets o
    for di, (_name, vec) in enumerate(DIRECTIONS):
        poll()  # a stop point per unit: the user's stop only
        if cancel is not None and di % 8 == 0:
            from .skeleton import _cancelled
            _cancelled(cancel, "hold check")
        blocked[:, :, di] = _blocked(X, Y, Z, K, owner, have, nb, vec, p, h)
    names = [n for n, _ in DIRECTIONS]
    for b in range(nb):
        if not have[b] or sum(have) == 1:              # (one piece alone has nothing to come apart from)
            res.bodies.append({"held": True, "free": []})
            continue
        rest = blocked[b].any(axis=0)
        free = [names[i] for i in range(ndir) if not rest[i]]
        res.bodies.append({"held": not free, "free": free})
    if pairs is None:
        pairs = [(a, b) for a in range(nb) for b in range(a + 1, nb) if blocked[a, b].any()]
    for a, b in pairs:
        free = [names[i] for i in range(ndir) if not blocked[a, b, i]]
        if use_own and not free and a != b and have[a] and have[b]:
            free, tried = _own_free(X, Y, Z, K, owner, int(a), int(b), p, h, cancel=cancel)
            res.own_directions[(int(a), int(b))] = tried
        res.pairs[(int(a), int(b))] = classify(free)
    res.seconds = time.perf_counter() - t0
    return res


def classify(free: Sequence[str]) -> dict:
    """{"level", "free", "lifts"} for one body's free directions relative to another (module doc, step 5)."""
    free = list(free)
    if not free:
        return {"level": "locked", "free": [], "lifts": None}
    zs = [direction_vector(n)[2] for n in free]
    if all(z > 1e-9 for z in zs):
        return {"level": "hooked", "free": free, "lifts": "up"}
    if all(z < -1e-9 for z in zs):
        return {"level": "hooked", "free": free, "lifts": "down"}
    return {"level": "loose", "free": free, "lifts": None}


#: how strongly a pair holds, for "at least as held as the original" (a hook keeps one vertical way off)
LEVEL_RANK = {"loose": 0, "hooked": 1, "locked": 2}


def original_holds(rec) -> bool:
    """v1.7 work-package (process rule, asked whether a part that can leave in only one direction is held:
    "separate parts"): how the ORIGINAL is read — a pair of the original holds its parts only when it is ``locked``
    (no straight way out).  A ``hooked`` pair (one way off, up or down) is read like a loose one: its parts are
    separate parts, printed apart.  ``rec``: a pair record or its level.  A hold a DESIGN makes (a pin's "lifts
    straight off upward", `keeps_hold`, the hold gate) is not read with this."""
    lvl = rec.get("level") if isinstance(rec, dict) else rec
    return lvl == "locked"


def in_plane_held(rec: dict) -> bool:
    """v1.3 (item 1): True when no in-plane direction is free — the pair is held in the plane and comes apart only
    along the vertical (a PIN HINGE printed in place: every wall vertical, so it turns about its knob and slides off
    along it, on the plate lifting off upward).  A locked or hooked pair is held in the plane too."""
    if rec is None:
        return False
    if rec.get("level") in ("locked", "hooked"):
        return True
    return not any(str(x).startswith("in-plane") for x in (rec.get("free") or []))


def keeps_hold(original: dict, now: dict) -> bool:
    """True when `now` holds at least as the original does: locked stays locked; a hook stays a hook the same way up
    (or becomes locked); a loose pair needs nothing."""
    lo, ln = original.get("level"), now.get("level")
    if lo == "loose":
        return True
    if lo == "locked":
        return ln == "locked"
    return ln == "locked" or (ln == "hooked" and now.get("lifts") == original.get("lifts"))


def free_words(free: Sequence[str]) -> str:
    """The free directions in plain words: "drops out downward", "lifts straight up", "slides out sideways (toward
    −x)", "comes off at an angle (up and toward +y)" — at most three phrases."""
    free = list(free)
    if not free:
        return "no straight way out"
    out = []
    if "up" in free:
        out.append("lifts straight up")
    if "down" in free:
        out.append("drops out downward")
    side = [n for n in free if n.startswith("in-plane ")]
    if side:
        az = [float(n.split()[1].rstrip("°")) for n in side]
        named = [_AZ_WORDS[int(a)] for a in az if float(a).is_integer() and int(a) in _AZ_WORDS]
        out.append("slides out sideways" + (f" (toward {', '.join(named[:3])})" if named else ""))
    obl = [n for n in free if n.split()[0] in ("up", "down") and "toward" in n]
    if obl and not side and len(out) < 3:
        ups = any(n.startswith("up ") for n in obl)
        downs = any(n.startswith("down ") for n in obl)
        out.append("comes off at an angle" + (" upward" if ups and not downs else " downward" if downs and not ups
                                               else ""))
    return ", ".join(out[:3])


def hooked_words(rec: dict) -> str:
    """A hooked pair's way off, plainly: "lifts straight off upward" / "drops away downward"."""
    return "lifts straight off upward" if rec.get("lifts") == "up" else "drops away downward"


def stack_bodies(stack, *, min_share: float = HOLD_MIN_SHARE) -> list:
    """The bodies of a stack as per-layer sections (`skeleton.section_bodies`), crumbs under ``min_share`` of the
    largest body's volume left out — biggest first."""
    from .joints import _body_sections
    from .skeleton import section_bodies
    bodies = _body_sections(stack, section_bodies(stack.sections))
    vol = [sum(float(s.area) for s in b if s is not None) for b in bodies]
    if not vol:
        return []
    vmax = max(vol)
    keep = [(v, b) for v, b in zip(vol, bodies) if v > min_share * vmax]
    keep.sort(key=lambda t: -t[0])
    return [b for _, b in keep]


def stack_hold(stack, *, pitch_mm: Optional[float] = None, cancel=None) -> tuple[list, HoldResult]:
    """(bodies, hold result) of a whole stack: every body against the rest (module doc)."""
    bodies = stack_bodies(stack)
    return bodies, hold_check(bodies, float(stack.layer_height_mm), pitch_mm=pitch_mm, cancel=cancel)


def match_bodies(ref: Sequence[Sequence], bodies: Sequence[Sequence]) -> list[Optional[int]]:
    """For each reference body, the body of `bodies` that holds most of its footprint, layer by layer (None when none
    overlaps it) — how the original's bodies are found in a redesign (a fused link: two reference bodies, one body)."""
    from .joints import _proj
    projs = [_proj(b) for b in bodies]
    out: list[Optional[int]] = []
    for r in ref:
        pr = _proj(r)
        best, bi = 0.0, None
        for i, q in enumerate(projs):
            if q.is_empty or pr.is_empty or not q.intersects(pr):
                continue
            # the shared volume, on every 8th layer (enough to tell bodies apart)
            v = 0.0
            for k in range(0, len(r), 8):
                a, b = r[k], bodies[i][k]
                if a is not None and b is not None and not a.is_empty and not b.is_empty and a.intersects(b):
                    v += float(a.intersection(b).area)
            if v > best:
                best, bi = v, i
        out.append(bi)
    return out


def body_points(bodies: Sequence[Sequence]) -> list:
    """Per body, a point well inside it — [x, y, k]: the centre of the largest circle inside its largest part, on its
    layer of largest area — how a body is found again in a later version of the design (joints are cut at the edges,
    this point is as far from them as the body allows)."""
    import shapely
    out = []
    for b in bodies:
        best, kb = None, None
        for k, s in enumerate(b):
            if s is not None and not s.is_empty and (best is None or s.area > best.area):
                best, kb = s, k
        if best is None:
            out.append(None)
            continue
        part = max(shapely.get_parts(best), key=lambda q: q.area)
        try:
            c = shapely.maximum_inscribed_circle(part, tolerance=max(1e-6, math.sqrt(part.area) * 1e-3)).coords[0]
        except Exception:                              # pragma: no cover - GEOS without the function
            c = part.representative_point().coords[0]
        out.append([float(c[0]), float(c[1]), int(kb)])
    return out


def _body_at(bodies: Sequence[Sequence], pt) -> Optional[int]:
    """The body whose section holds pt = [x, y, k] (else the nearest on that layer, within a few layers)."""
    import shapely
    if pt is None:
        return None
    x, y, k = float(pt[0]), float(pt[1]), int(pt[2])
    P = shapely.Point(x, y)
    best, bi = math.inf, None
    for dk in (0, 1, -1, 2, -2, 4, -4):
        kk = k + dk
        for i, b in enumerate(bodies):
            if 0 <= kk < len(b) and b[kk] is not None and not b[kk].is_empty:
                d = float(b[kk].distance(P))
                if d < best:
                    best, bi = d, i
        if best == 0.0:
            break
    return bi


def hold_gate(stack, reps, profile=None, *, plain: bool = False, cancel=None) -> tuple[Optional[str], dict]:
    """THE HOLD GATE (v1.1.1 FIX11, item 5): a Jointed candidate is offered only when its own sections keep every hold
    its report claims and every hold the original had (each link the original holds is fused, locked or hooked as
    claimed).  ``plain``: check the stack's plain sections — the STL as it reopens (`stack.plain_stack`).  Returns
    (why not, in plain words — None when it holds; info {"bodies", "held", "links": {link: level}, "seconds"})."""
    t0 = time.perf_counter()
    rep = next((r for r in reps or [] if getattr(r, "op", None) == "articulate_chevron"), None)
    if rep is None:
        return None, {}
    pa = rep.params or {}
    links = [e for e in (pa.get("links") or []) if isinstance(e, dict)]
    pts = ((pa.get("hold") or {}).get("body_points")) or []
    if not links or not pts:
        return None, {}
    st = stack
    if plain:
        from .stack import plain_stack
        st = plain_stack(stack, profile)
    printed = stack_bodies(st)
    if not printed:
        return "no part left to check", {}

    def ids(s) -> list:
        return [int(x) - 1 for x in str(s).split("+") if x.strip().isdigit()]
    # v1.2 B1: parts printed apart are judged ASSEMBLED — every part that prints away from its place (found at its
    # body point moved by its offset) goes back by that offset; the print-in-place joints move with their parts
    bodies, back = printed, {}
    abod = [x for x in ((pa.get("assembly") or {}).get("bodies") or []) if isinstance(x, dict)]
    turns = {}                                         # v1.7 work-package: a part printed turned (a slotted loop's H)
    for rec_ in abod:
        t_ = rec_.get("turn")
        if isinstance(t_, dict) and t_.get("print_point") is not None:
            bi = _body_at(printed, t_["print_point"])
            if bi is not None:
                turns[bi] = (rec_, t_)
    for rec_ in abod:                                  # (each part's own point, as assembled, + where it prints)
        p, off = rec_.get("point"), rec_.get("offset_mm") or [0.0, 0.0]
        if p is None or rec_.get("turn") or (abs(float(off[0])) < 1e-12 and abs(float(off[1])) < 1e-12):
            continue
        bi = _body_at(printed, [float(p[0]) + float(off[0]), float(p[1]) + float(off[1]), int(p[2])])
        if bi is not None:
            back[bi] = (float(off[0]), float(off[1]))
    if back:
        import shapely.affinity as aff
        bodies = [[aff.translate(s, -back[b][0], -back[b][1]) if s is not None and not s.is_empty else s for s in body]
                  if b in back else body for b, body in enumerate(printed)]
    if turns:
        # v1.7 work-package: a part printed turned goes back by its offset, then is turned back as modelled
        # (`joints.turned_back`) — judged where it sits once assembled, with everything it printed with
        import numpy as np
        import shapely.affinity as aff
        from .joints import turned_back
        bodies = list(bodies)
        for bi, (rec_, t_) in turns.items():
            off = rec_.get("offset_mm") or [0.0, 0.0]
            here = [aff.translate(s, -float(off[0]), -float(off[1])) if s is not None and not s.is_empty else s
                    for s in printed[bi]]
            M_ = np.asarray(t_["matrix"], dtype=float)
            pose_ = type("TurnRecord", (), {"matrix": lambda self, _m=M_: _m})()
            bodies[bi] = turned_back(here, {"pose": pose_, "lo_mm": t_["lo_mm"], "shift_mm": t_["shift_mm"]}, st,
                                     profile)
            back[bi] = (float(off[0]), float(off[1]))
    # v1.3.1 (pin and hole): a part set onto pins rests on their flanges, ``dz_layers`` up as assembled
    lift = {}
    for rec_ in abod:
        p, off, dz = rec_.get("point"), rec_.get("offset_mm") or [0.0, 0.0], int(rec_.get("dz_layers") or 0)
        if p is None or dz <= 0:
            continue
        bi = _body_at(printed, [float(p[0]) + float(off[0]), float(p[1]) + float(off[1]), int(p[2])])
        if bi is not None:
            lift[bi] = dz
    if lift:
        from .stack import EMPTY
        top = max(lift.values())
        n_ = max(len(b) for b in bodies) + top
        bodies = [([EMPTY] * lift.get(b, 0) + list(body) + [EMPTY] * (top - lift.get(b, 0)))[:n_]
                  for b, body in enumerate(bodies)]
    need, where = [], []
    for e in links:
        if e.get("state") not in ("locked", "hooked", "assemble", "pinned") and e.get("original_hold") in (None, "loose"):
            continue                                   # separate by design: nothing to keep
        if e.get("state") == "separate":               # v1.7 work-package: a pair the original only hooks prints as separate
            continue                                   # parts too (`original_holds`): it claims nothing
        if e.get("state") in ("fused", "loose"):       # (v1.3: loose parts claim nothing)
            continue
        bi_ = e.get("body_index")
        if abod and isinstance(bi_, (list, tuple)) and len(bi_) == 2 and max(bi_) < len(abod):
            def _pt(r_):                               # (v1.3.1: as assembled — a lifted part's layer is dz up)
                p_ = r_["point"]
                return None if p_ is None else [p_[0], p_[1], int(p_[2]) + int(r_.get("dz_layers") or 0)]
            ca, cb = _body_at(bodies, _pt(abod[bi_[0]])), _body_at(bodies, _pt(abod[bi_[1]]))   # v1.2 B1
            where.append((e, ca, cb))
            if ca is not None and cb is not None and ca != cb:
                need.append((min(ca, cb), max(ca, cb)))
            continue
        ba, bb = ids((e.get("bodies") or ["", ""])[0]), ids((e.get("bodies") or ["", ""])[1])
        if not ba or not bb or max(ba + bb) >= len(pts):
            continue
        ca, cb = _body_at(bodies, pts[ba[0]]), _body_at(bodies, pts[bb[0]])
        where.append((e, ca, cb))
        if ca is not None and cb is not None and ca != cb:
            need.append((min(ca, cb), max(ca, cb)))
    res = hold_check(bodies, float(st.layer_height_mm), pairs=sorted(set(need)), cancel=cancel)
    bad, levels = [], {}
    for e, ca, cb in where:
        if ca is None or cb is None:
            bad.append(f"link {e.get('link')}: its parts are not found in the design")
            continue
        if ca == cb:
            if e.get("state") in ("locked", "hooked", "assemble"):
                bad.append(f"link {e.get('link')}: said to move, but its two parts are one piece")
            levels[str(e.get("link"))] = "one piece"
            continue
        rec = res.pair(ca, cb) or {"level": "loose", "free": []}
        levels[str(e.get("link"))] = rec["level"]
        want = e.get("state")
        if want == "assemble" and e.get("shape") == "slot" and e.get("form") == "flat":
            # v1.7 work-package — a flat slotted ring is held except through its gap (process rule, told a C-ring can
            # come apart back through its gap: "Yes, again, seperate links with geometry slots should be an option"):
            # it passes when, with what the gap took put back on the opened part, this same reading is locked — the
            # gap is its only way apart.  Every other link is gated as before.
            why_f, lvl_f = _gap_only(e, bodies, ca, cb, rec, float(st.layer_height_mm), cancel)
            levels[str(e.get("link"))] = lvl_f
            if why_f:
                bad.append(f"link {e.get('link')}: {why_f}")
                continue
            fit = float(e.get("fit_um") or 0.0) / 1000.0
            dmin = _closest(bodies[ca], bodies[cb])
            if fit > 0 and dmin < ASSEMBLED_FIT_SHARE * fit:
                bad.append(f"link {e.get('link')}: assembled, its parts come within {dmin * 1000:.0f} µm of each other "
                           f"(the fit is {fit * 1000:.0f} µm), so they would not go together")
            continue
        if want == "assemble":                         # v1.2 B1: as said (locked / lifts off upward), and apart
            claimed = e.get("hold") or "locked"        # as printed
            ok = (rec["level"] == "locked" if claimed == "locked" else LEVEL_RANK[rec["level"]] >= 1)
            if ok and (ca not in back and cb not in back):
                bad.append(f"link {e.get('link')}: said to print apart, but neither part prints away from its place")
                continue
            fit = float(e.get("fit_um") or 0.0) / 1000.0
            dmin = _closest(bodies[ca], bodies[cb])
            if ok and fit > 0 and dmin < ASSEMBLED_FIT_SHARE * fit:
                # (a later pass — a repair of the printed layout — grew into the space the other part needs)
                bad.append(f"link {e.get('link')}: assembled, its parts come within {dmin * 1000:.0f} µm of each other "
                           f"(the fit is {fit * 1000:.0f} µm), so they would not go together")
                continue
            if not ok:
                bs = e.get("bodies") or ["?", "?"]
                bad.append(f"link {e.get('link')} (parts {bs[0]} / {bs[1]}, assembled) is said to be {claimed}, but "
                           f"part {bs[0]} {free_words(rec['free'])}")
            continue
        if want == "pinned":                           # v1.3: a pin hinge — held in the plane
            ok = in_plane_held(rec)
        else:
            ok = rec["level"] == "locked" if want == "locked" else LEVEL_RANK[rec["level"]] >= 1
        if not ok:
            bs = e.get("bodies") or ["?", "?"]
            bad.append(f"link {e.get('link')} (bodies {bs[0]} / {bs[1]}) is said to be {want or 'held'}, but body "
                       f"{bs[1]} {free_words(_flip(rec['free']))}")
    info = {"bodies": len(bodies), "held": res.n_held, "links": levels, "plain": bool(plain),
            "seconds": round(time.perf_counter() - t0, 1), "pose": "assembled" if back else "as printed"}
    if bad:
        why = ("reopened as an STL, " if plain else "") + "its links do not hold as it says: " + "; ".join(bad[:3])
        return why, info
    return None, info


def _flip(free: Sequence[str]) -> list:
    return [_opposite(x) for x in free]


def _gap_only(e: dict, bodies: list, ca: int, cb: int, rec: dict, h: float, cancel=None) -> tuple[str, str]:
    """v1.7 work-package, for `hold_gate`: (why not — '' when it holds, the level to report) for a flat slotted ring: ``rec``
    the gate's reading of the pair as cut; the same pair read again with the gap's material (``e["gap_fill"]``, [[layer,
    WKT], …], where the opened part sits once assembled) put back on the opened part (``body_index``[1]).  Locked with
    the gap filled: the gap is the only way apart ("through its gap").  A reading locked as cut is kept as locked."""
    import shapely
    bs = e.get("bodies") or ["?", "?"]
    if rec["level"] == "locked":
        return "", "locked"
    fill = e.get("gap_fill") or []
    bi = e.get("body_index") or []
    if not fill or len(bi) != 2:
        return (f"(parts {bs[0]} / {bs[1]}, assembled) is said to come apart only through its gap, but the record "
                "does not say what the gap took"), rec["level"]
    opened = cb                                        # (the pair is read as (the part that passes, the opened part))
    filled = list(bodies[opened])
    for k, w in fill:
        k = int(k)
        if 0 <= k < len(filled):
            g = shapely.from_wkt(w)
            filled[k] = g if filled[k] is None or filled[k].is_empty else shapely.union(filled[k], g)
    bodies_f = list(bodies)
    bodies_f[opened] = filled
    r2 = hold_check(bodies_f, h, pairs=[(min(ca, cb), max(ca, cb))], cancel=cancel)
    rf = r2.pair(ca, cb) or {"level": "loose", "free": []}
    if rf["level"] != "locked":
        return (f"(parts {bs[0]} / {bs[1]}, assembled) is said to come apart only through its gap, but with the gap "
                f"filled part {bs[0]} still {free_words(rf['free'])}"), rec["level"]
    return "", "through its gap"


#: v1.2 B1: assembled, two parts printed apart may come no closer than this share of their fit (ours)
ASSEMBLED_FIT_SHARE = 0.5


def _closest(a: Sequence, b: Sequence) -> float:
    """The closest two bodies come on any layer (mm; inf when they never share one) — 0 where they overlap."""
    best = math.inf
    for x, y in zip(a, b):
        if x is None or y is None or x.is_empty or y.is_empty:
            continue
        bx, by = x.bounds, y.bounds
        if bx[0] - by[2] > best or by[0] - bx[2] > best or bx[1] - by[3] > best or by[1] - bx[3] > best:
            continue
        best = min(best, float(x.distance(y)))
    return best


__all__ = ["DIRECTIONS", "HoldResult", "LEVEL_RANK", "body_points", "classify", "free_words", "hold_check", "hold_gate",
           "hooked_words", "in_plane_held", "keeps_hold", "match_bodies", "original_holds", "stack_bodies",
           "stack_hold"]
