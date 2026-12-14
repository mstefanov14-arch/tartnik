"""
ajslice.optimize.metrics — how close a candidate stays to the ORIGINAL design, and how printable it is (v1.0, B3).

The overall volume is key; what must survive is whatever keeps the silhouette of the shape.
So (docs/PLAN_v1.0.md §2): volume IoU first, silhouette IoU (top / front / side) second, mean surface distance third.

`compare(original, candidate, *, profile=None, result=None) -> contracts.Metrics` (contract):

* ``volume_iou`` = |A ∩ B| / |A ∪ B|: EXACT from the layer polygons when both stacks are on the same layer grid (the
  normal case — the limit of the brief's voxels, one layer per voxel row), computed once per run of identical layers
  (`stack.layer_runs`, 0.1 µm); on the common voxel grid otherwise (`stack.voxel_frame`: XY pitch ≈ one bead / 2,
  finer for small parts);
* ``silhouette_iou`` = the IoU of the projections: top (along Z: the layers OR-ed on a raster of one bead / 4), front (along
  Y) and side (along X) — exact (each layer projects to intervals) on the same grid, voxels otherwise;
* ``mean_dist_um`` / ``max_dist_um`` = the symmetric surface distance between the two voxel surfaces (mean over both
  surfaces, and the larger one-sided maximum — the Hausdorff distance), µm; 0 for identical stacks; the resolution is
  the voxel (± one pitch);
* ``added_mm3`` / ``removed_mm3`` / ``volume_ratio`` — exact, from the layer polygons (Σ area(C_k − O_k) × h …);
* ``elements`` = {name: (original, candidate)}: ``holes`` (the most holes any one layer has), ``holes_top`` (openings
  through the top silhouette), ``bodies`` (connected 3D bodies: layer parts that overlap the next layer's join),
  ``symmetry`` (rotational order of the top silhouette: N-fold, 0 = round, 1 = none);
* from ``result`` (the candidate's `pipeline.SliceResult`): FAIL / WARN layers, predicted features, print time
  (deposition + travel + shutter cycles when known, ours), the mean coverage of the designed sections
  (`preview.coverage`, when that module is implemented in this build; else None).

v1.6 (the deviation: the original STL's skin, scaled, and what printed outside that ghost mapped):
`deviation(original, plan)` — what the candidate's slice PRINTS (`review.deposit`,
the one deposit model) against the original's sections on about `DEVIATION_LAYERS` layers: the largest and
95th-percentile jut (µm), the share of the original's area printed outside it, the share left unprinted, and the
as-printed match (ours).  `compare` sets it as ``m.deviation`` (read with `deviation_of`; not a field of the frozen
contract) when `result` is the candidate's own slice (`plan_is_of`); `deviation_rank(m)` is the key part that leads
the ranking, before the volume match.

`heatmap(original, candidate, mesh=None)` — the candidate mesh's per-vertex signed distance to the original, µm:
+ where material was ADDED (the vertex lies outside the original's section of its layer), − where material was REMOVED
(inside it), 0 on the original surface.  XY distance within the layer the vertex bounds (every AJ change is a layer
change); a layer the original does not have uses the nearest original layer with the Z gap added.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import shapely

from .contracts import Metrics, SectionStack
from .stack import (EMPTY, layer_bounds_mm, layer_geometry, layer_runs, stack_to_mesh, voxel_frame, voxelize)

#: rotational symmetry: orders tested, polar samples, the score a rotation must reach (ours) [ASSUMED]
SYM_MAX_ORDER = 48
SYM_N_THETA = 2520             # divisible by 1–10, 12, 14, 15, 18, 20, 21, 24, 28, 30, 35, 36, 40, 42, 45 …
SYM_THRESHOLD = 0.85
SYM_ROUND = 0.02               # non-rotational part below 2 % of the silhouette → round (order 0)
SYM_RASTER_PX = 360            # the top silhouette raster: at least this many pixels across …
SYM_RASTER_MAX_PX = 1024       # … at most this many (pitch one bead / 4 in between)
#: surface-distance samples per surface (a deterministic stride above this; ours)
DIST_MAX_POINTS = 400_000
#: coverage: at most this many layers are sampled (evenly) for the mean coverage — few, because the bead-overlap
#: model costs seconds per layer on a dense lattice (ours)
COVERAGE_MAX_LAYERS = 4
#: v1.6: the deviation of what prints from the model's skin is measured on about this many layers (every
#: n-th, `review.sample_ks`) — twice the review's 12, since it ranks the designs (ours)
DEVIATION_LAYERS = 24
#: v1.6: the jut distribution is sampled on a grid of this share of a line width (≈ 3.4 µm at 55 µm; ours) …
JUT_PITCH_LINES = 1.0 / 16.0
#: … with at most this many grid points per layer (the pitch grows above it; ours)
JUT_MAX_POINTS = 40_000
#: v1.6: two designs whose as-printed match differs by less than this rank by the volume match instead (the
#: deviation is sampled, the volume match exact) [ASSUMED] (ours)
DEVIATION_TIE = 0.01
try:                                                   # v1.6 the registry (one entry per assumed value)
    from ..assumptions import Assumption, register
    register(Assumption(
        name="DEVIATION_TIE", module=__name__, value=lambda: DEVIATION_TIE * 100.0, unit="%",
        decides="the ranking of designs: an as-printed match closer than this counts as equal, and the volume match "
                "decides",
        source="[ASSUMED] ours, v1.6: the deviation is sampled on about 24 layers", measured_by=""))
except ImportError:                                    # pragma: no cover - a build without the registry
    pass


# --------------------------------------------------------------------------- #
# the original's side of the scoring, computed once per run (v1.7)
# --------------------------------------------------------------------------- #
# `compare(original, …)` is called once per candidate with the SAME original: its layer geometries and their front /
# side intervals, its voxels, voxel surface, surface samples and their k-d tree, and its top-silhouette raster were
# computed again for every candidate.  `compare` now registers its original here (one original at a time) and the
# helpers reuse that original's side.  The cache holds the same objects the old code computed, so every number is the
# same bit for bit.  It lives as long as its original: a weak reference drops it when the original is collected (the
# run's end), a new original replaces it, and its voxel part keeps at most SIDE_MAX_FRAMES grids (ours).
SIDE_MAX_FRAMES = 2                      # confirmed by the maintainer, 2026-11-16


class _Side:
    """The cached side of one original stack (see above)."""

    def __init__(self, stack: SectionStack, ref, sig: tuple):
        self.ref, self.sig = ref, sig
        self.geoms: dict = {}                          # k → layer_geometry(original, k)
        self.ivals: dict = {}                          # (k, axis) → _intervals(layer k, axis)
        self.frames: dict = {}                         # ("vox" | "top", grid…) → {"occ", "surf", "idx", "sel", "tree"} | {"top"}

    def geom(self, stack: SectionStack, k: int):
        g = self.geoms.get(k)
        if g is None:
            g = self.geoms[k] = layer_geometry(stack, k)
        return g

    def intervals(self, stack: SectionStack, k: int, axis: int):
        key = (k, axis)
        iv = self.ivals.get(key)
        if iv is None:
            iv = self.ivals[key] = _intervals(self.geom(stack, k), axis)
        return iv

    def frame(self, key: tuple) -> dict:
        """The cached entry of one grid: voxel grids and top rasters each keep at most SIDE_MAX_FRAMES (the oldest
        goes first)."""
        f = self.frames.get(key)
        if f is None:
            same = [k for k in self.frames if k[0] == key[0]]
            for k in same[:max(0, len(same) - SIDE_MAX_FRAMES + 1)]:
                self.frames.pop(k)
            f = self.frames[key] = {}
        return f


_SIDE: Optional[_Side] = None


def _stack_sig(stack: SectionStack) -> tuple:
    """What the cached side depends on: the layer grid and the section / pillar objects (operators build new stacks;
    they never mutate one — `stack.layer_runs` relies on the same)."""
    return (int(stack.n_layers), float(stack.layer_height_mm), tuple(float(z) for z in stack.z_mm),
            tuple(map(id, stack.sections)), tuple(map(id, stack.pillars or [])))


def _drop_side(ref) -> None:
    global _SIDE
    if _SIDE is not None and _SIDE.ref is ref:
        _SIDE = None


def _register_side(stack: SectionStack) -> Optional[_Side]:
    """The cached side of `stack`, made the registered one (replacing any other)."""
    global _SIDE
    import weakref
    sig = _stack_sig(stack)
    s = _SIDE
    if s is not None and s.ref() is stack and s.sig == sig:
        return s
    try:
        ref = weakref.ref(stack, _drop_side)
    except TypeError:                                  # a stand-in that cannot be weakly referenced: no cache
        _SIDE = None
        return None
    _SIDE = _Side(stack, ref, sig)
    return _SIDE


def _side_of(stack: SectionStack) -> Optional[_Side]:
    """The registered side when `stack` is its (unchanged) original, else None (never registers)."""
    s = _SIDE
    if s is None or s.ref() is not stack:
        return None
    if s.sig != _stack_sig(stack):                     # (changed in place: never reuse)
        _drop_side(s.ref)
        return None
    return s


def clear_side_cache() -> None:
    """Forget the cached original (tests; the cache otherwise ends with its original)."""
    global _SIDE
    _SIDE = None


def _frame_key(frame: dict) -> tuple:
    return ("vox",) + tuple(sorted((k, float(v)) for k, v in frame.items()))


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int(np.count_nonzero(a | b))
    return 1.0 if u == 0 else float(np.count_nonzero(a & b)) / u


def _layer_map(original: SectionStack, candidate: SectionStack) -> dict[int, Optional[int]]:
    """candidate layer → original layer at the same slice plane (within half a layer), else None."""
    zo = np.asarray(original.z_mm, dtype=float)
    out: dict[int, Optional[int]] = {}
    h = min(float(original.layer_height_mm), float(candidate.layer_height_mm))
    for k, z in enumerate(candidate.z_mm):
        if len(zo) == 0:
            out[k] = None
            continue
        i = int(np.argmin(np.abs(zo - float(z))))
        out[k] = i if abs(zo[i] - float(z)) < h / 2.0 else None
    return out


def same_grid(original: SectionStack, candidate: SectionStack) -> bool:
    """Same layers: count, layer height and slice planes (the exact metrics need it)."""
    if original.n_layers != candidate.n_layers:
        return False
    if not math.isclose(float(original.layer_height_mm), float(candidate.layer_height_mm), rel_tol=1e-9):
        return False
    h = float(original.layer_height_mm)
    return bool(np.allclose(np.asarray(original.z_mm, float), np.asarray(candidate.z_mm, float), rtol=0, atol=1e-6 * h))


def _segments(*stacks: SectionStack) -> list[tuple[int, int]]:
    """[k0, k1) layer ranges over which EVERY given stack is one run (`stack.layer_runs`)."""
    n = stacks[0].n_layers
    cuts = {0, n}
    for s in stacks:
        for k0, _ in layer_runs(s):
            cuts.add(k0)
    cuts = sorted(c for c in cuts if 0 <= c <= n)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _intervals(g, axis: int) -> list[tuple[float, float]]:
    """The projection of a section onto X (axis 0) or Y (axis 1): the merged [lo, hi] of its parts."""
    if g is None or g.is_empty:
        return []
    iv = sorted((p.bounds[axis], p.bounds[axis + 2]) for p in shapely.get_parts(g) if p.geom_type == "Polygon")
    out: list[list[float]] = []
    for lo, hi in iv:
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def _iv_len(iv) -> float:
    return float(sum(b - a for a, b in iv))


def _iv_inter(a, b) -> float:
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def exact_overlap(original: SectionStack, candidate: SectionStack) -> Optional[dict]:
    """Exact volumes (mm³) and front / side projection areas from the layer polygons, run by run — None when the
    two stacks are not on the same layer grid (`same_grid`)."""
    if not same_grid(original, candidate):
        return None
    h = float(original.layer_height_mm)
    acc = dict(original=0.0, candidate=0.0, inter=0.0, added=0.0, removed=0.0, front_i=0.0, front_u=0.0,
               side_i=0.0, side_u=0.0)
    segs = _segments(original, candidate)
    side = _side_of(original)                          # (the original's layers once per run)
    A = np.array([side.geom(original, a) if side is not None else layer_geometry(original, a) for a, _ in segs],
                 dtype=object)
    B = np.array([layer_geometry(candidate, a) for a, _ in segs], dtype=object)
    w = np.array([(b - a) * h for a, b in segs], dtype=float)
    if len(segs):
        inter = shapely.area(shapely.intersection(A, B))
        aa, ab = shapely.area(A), shapely.area(B)
        acc["original"], acc["candidate"] = float((aa * w).sum()), float((ab * w).sum())
        acc["inter"] = float((inter * w).sum())
        acc["added"] = float(((ab - inter) * w).sum())
        acc["removed"] = float(((aa - inter) * w).sum())
        for (a, b), ga, gb, ww in zip(segs, A, B, w):
            for ax, key in ((0, "front"), (1, "side")):
                ia = side.intervals(original, a, ax) if side is not None else _intervals(ga, ax)
                ib = _intervals(gb, ax)
                ii = _iv_inter(ia, ib)
                acc[key + "_i"] += ii * ww
                acc[key + "_u"] += (_iv_len(ia) + _iv_len(ib) - ii) * ww
    return acc


def exact_volumes(original: SectionStack, candidate: SectionStack) -> dict[str, float]:
    """{"original", "candidate", "added", "removed"} mm³ from the layer polygons (sections ∪ pillar drops); layers are
    paired by slice plane when the two grids differ."""
    ex = exact_overlap(original, candidate)
    if ex is not None:
        return {k: ex[k] for k in ("original", "candidate", "added", "removed")}
    ho, hc = float(original.layer_height_mm), float(candidate.layer_height_mm)
    go = [layer_geometry(original, k) for k in range(original.n_layers)]
    gc = [layer_geometry(candidate, k) for k in range(candidate.n_layers)]
    vo = float(sum(g.area for g in go)) * ho
    vc = float(sum(g.area for g in gc)) * hc
    mp = _layer_map(original, candidate)
    pairs = [(k, i) for k, i in mp.items() if i is not None]
    added = removed = 0.0
    if pairs:
        A = np.array([gc[k] for k, _ in pairs], dtype=object)
        B = np.array([go[i] for _, i in pairs], dtype=object)
        added = float(shapely.area(shapely.difference(A, B)).sum()) * hc
        removed = float(shapely.area(shapely.difference(B, A)).sum()) * ho
    matched_c = {k for k, _ in pairs}
    matched_o = {i for _, i in pairs}
    added += float(sum(gc[k].area for k in range(len(gc)) if k not in matched_c)) * hc
    removed += float(sum(go[i].area for i in range(len(go)) if i not in matched_o)) * ho
    return {"original": vo, "candidate": vc, "added": added, "removed": removed}


def holes_per_layer(stack: SectionStack, min_area_mm2: float = 1e-6) -> list[int]:
    out = [0] * stack.n_layers
    for k0, k1 in layer_runs(stack):
        g = layer_geometry(stack, k0)
        n = 0
        for p in (shapely.get_parts(g) if not g.is_empty else []):
            if p.geom_type == "Polygon":
                n += sum(1 for r in p.interiors if shapely.Polygon(r).area >= min_area_mm2)
        out[k0:k1] = [n] * (k1 - k0)
    return out


#: a connected piece counts as a BODY only with at least this share of the largest body's volume (ours): the Eiffel at
#: 500 µm is one body and 3,310 slivers of thin braces (0.02 % each) that a slice cuts apart — counting them made it
#: "articulated" and kept G1's clearance zones around every sliver.  Equal pieces (9 coasters, an array of dots) all count.
BODY_MIN_SHARE = 0.01


def bodies(stack: SectionStack) -> int:
    """Connected 3D bodies: the polygons of every run of identical layers, joined when they overlap a polygon of the
    next run (within a run each polygon continues itself); pieces under BODY_MIN_SHARE of the largest are slivers, not
    bodies."""
    runs = layer_runs(stack)
    parts = []
    for k0, _ in runs:
        g = layer_geometry(stack, k0)
        parts.append([p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0]
                     if not g.is_empty else [])
    base, idx = [], 0
    for ps in parts:
        base.append(idx)
        idx += len(ps)
    if idx == 0:
        return 0
    parent = list(range(idx))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in range(len(parts) - 1):
        lo, hi = parts[r], parts[r + 1]
        if not lo or not hi:
            continue
        tree = shapely.STRtree(lo)
        for j, p in enumerate(hi):
            for i in tree.query(p, predicate="intersects"):
                if lo[int(i)].relate_pattern(p, "T********"):   # interiors overlap (cheaper than the intersection)
                    ra, rb = find(base[r] + int(i)), find(base[r + 1] + j)
                    if ra != rb:
                        parent[ra] = rb
    vol: dict = {}
    for r, ((k0, k1), ps) in enumerate(zip(runs, parts)):
        for i, p in enumerate(ps):
            root = find(base[r] + i)
            vol[root] = vol.get(root, 0.0) + p.area * (k1 - k0)
    vmax = max(vol.values())
    return sum(1 for v in vol.values() if v >= BODY_MIN_SHARE * vmax)


def top_raster(stacks, px: int = SYM_RASTER_PX, frame: Optional[tuple] = None):
    """(masks, (x0, y0, pitch)): each stack's top silhouette (every layer OR-ed, one raster per run) on one 2D grid
    `px` pixels across the stacks' common XY bounds (+ 2 px)."""
    from .stack import bounds_xy, raster_section
    if frame is None:
        bb = [b for b in (bounds_xy(s) for s in stacks) if b is not None]
        if not bb:
            return [np.zeros((1, 1), dtype=bool) for _ in stacks], (0.0, 0.0, 1.0)
        x0, y0 = min(b[0] for b in bb), min(b[1] for b in bb)
        x1, y1 = max(b[2] for b in bb), max(b[3] for b in bb)
        p = max(x1 - x0, y1 - y0) / px
        if not p > 0:
            return [np.zeros((1, 1), dtype=bool) for _ in stacks], (0.0, 0.0, 1.0)
        frame = (x0 - 2 * p, y0 - 2 * p, p, int(math.ceil((y1 - y0) / p)) + 4, int(math.ceil((x1 - x0) / p)) + 4)
    x0, y0, p, ny, nx = frame
    out = []
    for s in stacks:
        side = _side_of(s)                             # (the original's raster once per grid)
        f = side.frame(("top", float(x0), float(y0), float(p), int(ny), int(nx))) if side is not None else None
        if f is not None and "top" in f:
            out.append(f["top"].copy())
            continue
        m = np.zeros((ny, nx), dtype=bool)
        for k0, _ in layer_runs(s):
            g = layer_geometry(s, k0)
            if not g.is_empty:
                m |= raster_section(g, x0, y0, p, (ny, nx))
        if f is not None:
            f["top"] = m.copy()
        out.append(m)
    return out, (x0, y0, p)


def holes_top_raster(mask: np.ndarray, min_px: int = 4) -> int:
    """Openings through a top-silhouette raster: background regions not touching the border (≥ `min_px` pixels)."""
    from scipy.ndimage import label
    if not mask.any():
        return 0
    lab, n = label(~mask)
    if n == 0:
        return 0
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    return int(sum(1 for i in range(1, n + 1) if i not in border and sizes[i] >= min_px))


def rotational_order(mask: np.ndarray, *, max_order: int = SYM_MAX_ORDER, threshold: float = SYM_THRESHOLD) -> int:
    """Rotational symmetry order of a 2D mask about its centroid: the largest N ≤ `max_order` whose 360°/N rotation
    reproduces the non-rotational part of the shape (score ≥ `threshold`); 0 = round (no non-rotational part), 1 =
    none.  Score = 1 − Σ r·|P − rot(P)| / Σ r·|P − mean_θ P| on a polar resampling P(r, θ) (0 for an unrelated
    rotation, 1 for an exact symmetry; ours)."""
    from scipy.ndimage import map_coordinates
    ys, xs = np.nonzero(mask)
    if len(xs) < 16:
        return 1
    cy, cx = float(ys.mean()), float(xs.mean())
    R = float(np.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).max())) + 1.0
    nr = int(max(16, min(256, R)))
    r = (np.arange(nr) + 0.5) / nr * R
    t = np.arange(SYM_N_THETA) * (2.0 * math.pi / SYM_N_THETA)
    X = cx + r[:, None] * np.cos(t)[None, :]
    Y = cy + r[:, None] * np.sin(t)[None, :]
    P = map_coordinates(mask.astype(float), [Y, X], order=1, mode="constant", cval=0.0)
    w = r[:, None]
    dev = float((w * np.abs(P - P.mean(axis=1, keepdims=True))).sum())
    tot = float((w * P).sum())
    if tot <= 0:
        return 1
    if dev < SYM_ROUND * tot:
        return 0
    best = 1
    for n in range(2, int(max_order) + 1):
        s = int(round(SYM_N_THETA / n))
        d = float((w * np.abs(P - np.roll(P, s, axis=1))).sum())
        if 1.0 - d / dev >= threshold:
            best = n
    return best


def raster_px(stacks, profile=None) -> int:
    """Pixels across for the top-silhouette rasters: a pitch of one bead / 4 (so a one-bead strut spans ~4 pixels),
    between SYM_RASTER_PX and SYM_RASTER_MAX_PX."""
    from .stack import bounds_xy
    lw = float(profile.line_width_mm) if profile is not None else 0.0563
    bb = [b for b in (bounds_xy(s) for s in stacks) if b is not None]
    if not bb:
        return SYM_RASTER_PX
    ext = max(max(b[2] for b in bb) - min(b[0] for b in bb), max(b[3] for b in bb) - min(b[1] for b in bb))
    return int(min(SYM_RASTER_MAX_PX, max(SYM_RASTER_PX, math.ceil(ext / (lw / 4.0)))))


def openings_top(stack: SectionStack, min_area_mm2: float = 0.0) -> int:
    """Openings through the top silhouette (the holes of the union of every layer), exact."""
    geoms = [layer_geometry(stack, k0) for k0, _ in layer_runs(stack)]
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms:
        return 0
    u = shapely.union_all(geoms)
    return int(sum(1 for p in shapely.get_parts(u) if p.geom_type == "Polygon"
                   for r in p.interiors if shapely.Polygon(r).area >= min_area_mm2))


def elements(stack: SectionStack, *, profile=None, top_mask: Optional[np.ndarray] = None) -> dict:
    """The design elements the "no element is deleted" rule counts: holes (the most any one layer has), openings
    through the top silhouette, bodies, rotational symmetry order of the top silhouette (0 round, 1 none); with a
    profile (v1.1 F1) also the front / side see-through openings ("openings_front", "openings_side") and the bores.
    Cached on the stack while its section / pillar lists hold the same objects (the original is compared with every
    candidate)."""
    lw = float(profile.line_width_mm) if profile is not None else 0.0563
    sig = (lw, profile is not None, stack.n_layers, tuple(map(id, stack.sections)), tuple(map(id, stack.pillars or [])))
    hit = getattr(stack, "_elements_cache", None)
    if top_mask is None and hit is not None and hit[0] == sig:
        return dict(hit[1])
    hp = holes_per_layer(stack, min_area_mm2=(lw / 2.0) ** 2)
    if top_mask is None:
        top_mask = top_raster([stack], px=raster_px([stack], profile))[0][0]
    out = {"holes": int(max(hp)) if hp else 0, "holes_top": openings_top(stack, (lw / 2.0) ** 2),
           "bodies": bodies(stack), "symmetry": rotational_order(top_mask) if top_mask.any() else 1}
    # v1.1 F1: the front (XZ) and side (YZ) see-through openings — windows, doors, arches — and the bores (a hole
    # through a compact column over a z-range: Benchy's chimney), as `elements.find_elements` finds them in the design
    if profile is not None:
        try:
            from .elements import counts, find_elements
            c = counts(find_elements(stack, profile))
            out.update({"openings_front": c["openings_front"], "openings_side": c["openings_side"],
                        "bores": c["bores"]})
        except Exception:                              # never fatal: the other counts stand
            import logging
            logging.getLogger(__name__).debug("metrics.elements: find_elements failed", exc_info=True)
    try:
        stack._elements_cache = (sig, dict(out))
    except Exception:
        pass
    return out


def surface_distance_um(A: np.ndarray, B: np.ndarray, frame: dict) -> tuple[float, float]:
    """(symmetric mean, max) distance between the voxel surfaces of A and B, µm (0, 0 when identical; inf when exactly
    one is empty)."""
    return _surface_distance(A, B, frame, None)


def _voxel_surface(A: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion
    st = np.zeros((3, 3, 3), dtype=bool)
    st[1, 1, :] = st[1, :, 1] = st[:, 1, 1] = True
    return A & ~binary_erosion(A, structure=st, border_value=0)


def _surface_idx(s: np.ndarray) -> np.ndarray:
    """The surface voxels' indices (nz, ny, nx) the distance samples (a deterministic stride above DIST_MAX_POINTS)."""
    idx = np.argwhere(s)
    if len(idx) > DIST_MAX_POINTS:
        idx = idx[:: int(math.ceil(len(idx) / DIST_MAX_POINTS))]
    return idx


def _sampled(shape, idx: np.ndarray) -> np.ndarray:
    """A grid that is True at the sampled surface voxels `idx`."""
    sel = np.zeros(shape, dtype=bool)
    if len(idx):
        sel[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return sel


def _nearest(tree_of, p: np.ndarray, idx: np.ndarray, sel_other: np.ndarray) -> np.ndarray:
    """Distance from each point `p` (voxel `idx`) to the nearest point of the other surface's samples (the k-d tree
    `tree_of()`).  A point that IS one of the other's samples (the same voxel, so the same coordinates) is 0 exactly —
    the k-d tree's answer for it — and is not queried (most of a candidate's surface is the original's)."""
    d = np.zeros(len(p))
    need = ~sel_other[idx[:, 0], idx[:, 1], idx[:, 2]]
    if need.any():
        d[need], _ = tree_of().query(p[need], k=1)
    return d


def _surface_distance(A: np.ndarray, B: np.ndarray, frame: dict, fa: Optional[dict]) -> tuple[float, float]:
    """`surface_distance_um`; ``fa`` is the original's cached entry for this grid (A's surface, samples, the
    sampled grid and the k-d tree, filled on first use)."""
    from scipy.spatial import cKDTree
    if not A.any() and not B.any():
        return 0.0, 0.0
    if not A.any() or not B.any():
        return math.inf, math.inf
    fa = {} if fa is None else fa
    if "surf" not in fa:
        fa["surf"] = _readonly(_voxel_surface(A))
    sA = fa["surf"]
    sB = _voxel_surface(B)
    if np.array_equal(sA, sB):
        return 0.0, 0.0
    scale = np.array([frame["dz"], frame["pitch"], frame["pitch"]])
    if "sel" not in fa:
        idx = _readonly(_surface_idx(sA))
        fa["idx"], fa["sel"] = idx, _readonly(_sampled(sA.shape, idx))
    ia, ib = fa["idx"], _surface_idx(sB)
    pa, pb = ia * scale, ib * scale

    def tree_a():
        if "tree" not in fa:
            fa["tree"] = cKDTree(pa)
        return fa["tree"]
    da = _nearest(lambda: cKDTree(pb), pa, ia, _sampled(sB.shape, ib))
    db = _nearest(tree_a, pb, ib, fa["sel"])
    mean = (float(da.sum()) + float(db.sum())) / (len(da) + len(db))
    return mean * 1000.0, max(float(da.max()), float(db.max())) * 1000.0


def _from_result(m: Metrics, result) -> None:
    from ..pipeline import print_time_block
    try:
        c = result.layer_status_counts()
        m.fail_layers, m.warn_layers = int(c.get("fail", 0)), int(c.get("warn", 0))
    except Exception:
        pass
    try:
        m.features = int(result.plan.predicted_features())
    except Exception:
        pass
    try:
        pt = print_time_block(result.plan, result.travel())
        m.print_time_s = pt.get("total_seconds") if pt.get("total_seconds") is not None else pt.get("seconds")
    except Exception:
        m.print_time_s = None
    m.coverage = mean_coverage(result.plan)


def mean_coverage(plan) -> Optional[float]:
    """Mean coverage of the designed sections (`preview.coverage.plan_coverage`, ≤ COVERAGE_MAX_LAYERS layers sampled
    evenly), None when the module is not implemented in this build or fails."""
    try:
        from ..preview.coverage import coverage_summary           # B2 (v1.0): sampled, the summary's own block
        mc = coverage_summary(plan, max_layers=COVERAGE_MAX_LAYERS).get("mean_coverage")
        return None if mc is None else float(mc)
    except NotImplementedError:
        return None
    except ImportError:
        pass
    except Exception:
        return None
    try:
        from ..preview.coverage import plan_coverage
    except Exception:
        return None
    ks = sorted((plan.design or {}).keys()) or [L.k for L in plan.layers if L.polygons]
    if not ks:
        return None
    if len(ks) > COVERAGE_MAX_LAYERS:
        ks = [ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, COVERAGE_MAX_LAYERS)]
    try:
        covs = plan_coverage(plan, ks)
    except NotImplementedError:
        return None
    except Exception:
        return None
    vals = [float(c.coverage) for c in covs if getattr(c, "design", None) is not None and not c.design.is_empty]
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------------------- #
# the contract
# --------------------------------------------------------------------------- #
def compare(original: SectionStack, candidate: SectionStack, *, profile=None, result=None,
            pitch_mm: Optional[float] = None, with_elements: bool = True) -> Metrics:
    """Fidelity of `candidate` to `original` (same envelope) + its printability from `result` — see the module doc."""
    side = _register_side(original)                    # (the original's side, once per run)
    frame = voxel_frame([original, candidate], pitch_mm=pitch_mm, profile=profile)
    ex = exact_overlap(original, candidate)
    vol = exact_volumes(original, candidate) if ex is None else ex
    (to, tc), _ = top_raster([original, candidate], px=raster_px([original, candidate], profile))
    if frame is None:
        m = Metrics(volume_iou=1.0, silhouette_iou={"top": 1.0, "front": 1.0, "side": 1.0}, mean_dist_um=0.0,
                    max_dist_um=0.0, volume_ratio=1.0, added_mm3=0.0, removed_mm3=0.0)
    else:
        fa = side.frame(_frame_key(frame)) if side is not None else {}      # (the original's grid once)
        if "occ" not in fa:
            fa["occ"] = _readonly(voxelize(original, frame).occ)
        A = fa["occ"]
        B = voxelize(candidate, frame).occ
        mean_d, max_d = _surface_distance(A, B, frame, fa)
        if ex is not None:                       # exact: same layer grid (the normal case)
            u = ex["original"] + ex["candidate"] - ex["inter"]
            viou = ex["inter"] / u if u > 0 else 1.0
            front = ex["front_i"] / ex["front_u"] if ex["front_u"] > 0 else 1.0
            side = ex["side_i"] / ex["side_u"] if ex["side_u"] > 0 else 1.0
        else:                                    # different layer grids: on the common voxel grid
            viou, front, side = _iou(A, B), _iou(A.any(axis=1), B.any(axis=1)), _iou(A.any(axis=2), B.any(axis=2))
        m = Metrics(volume_iou=float(viou),
                    silhouette_iou={"top": _iou(to, tc), "front": float(front), "side": float(side)},
                    mean_dist_um=mean_d, max_dist_um=max_d,
                    volume_ratio=(vol["candidate"] / vol["original"]) if vol["original"] > 0 else
                    (1.0 if vol["candidate"] == 0 else math.inf),
                    added_mm3=float(vol["added"]), removed_mm3=float(vol["removed"]))
    if with_elements:
        eo, ec = elements(original, profile=profile), elements(candidate, profile=profile)
        m.elements = {k: (eo[k], ec[k]) for k in eo}
    if result is not None:
        _from_result(m, result)
        # v1.6: what the candidate PRINTS against the original's skin — `m.deviation` (a dict, `deviation`;
        # not a contract field: read it with `deviation_of`).  Only when the slice is the scored stack's own: a Jointed
        # design scored as assembled has a laid-apart slice, and moving its print back is not done here (None).
        m.deviation = None
        try:
            plan = getattr(result, "plan", None)
            if plan is not None and plan_is_of(candidate, plan):
                m.deviation = deviation(original, plan)
        except Exception:                                  # never fatal: the other scores stand
            import logging
            logging.getLogger(__name__).warning("metrics.compare: the deviation failed", exc_info=True)
    return m


def plan_is_of(stack: SectionStack, plan, n_check: int = 3) -> bool:
    """`plan` was sliced from `stack` (its `plan.design` holds the stack's layers: area and bounds of a few non-empty
    layers agree to 1e-6) — False for the laid-apart slice of a design scored as assembled."""
    design = getattr(plan, "design", None) or {}
    if int(getattr(plan, "n_layers", -1)) != int(stack.n_layers):
        return False
    if not design:
        return True                                        # (a plan without its design: nothing says otherwise)
    ks = [k for k in range(stack.n_layers) if not layer_geometry(stack, k).is_empty]
    if not ks:
        return True
    for k in [ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, min(n_check, len(ks)))]:
        a, b = layer_geometry(stack, k), design.get(k)
        if b is None or b.is_empty:
            return False
        tol = 1e-6 * max(1.0, max(abs(v) for v in a.bounds))
        if abs(float(a.area) - float(b.area)) > 1e-6 * max(float(a.area), 1e-12) + 1e-15:
            return False
        if any(abs(u - v) > tol for u, v in zip(a.bounds, b.bounds)):
            return False
    return True


def silhouette_mean(m: Metrics) -> float:
    s = m.silhouette_iou or {}
    vals = [float(v) for v in s.values()]
    return float(np.mean(vals)) if vals else 0.0


def metrics_dict(m: Metrics) -> dict:
    """JSON-able Metrics (inf → None, tuples → lists)."""
    def num(v):
        if v is None:
            return None
        v = float(v)
        return None if not math.isfinite(v) else round(v, 6)
    dv = deviation_of(m)
    return {"volume_iou": num(m.volume_iou), "silhouette_iou": {k: num(v) for k, v in (m.silhouette_iou or {}).items()},
            "mean_dist_um": num(m.mean_dist_um), "max_dist_um": num(m.max_dist_um), "volume_ratio": num(m.volume_ratio),
            "added_mm3": num(m.added_mm3), "removed_mm3": num(m.removed_mm3),
            "elements": {k: list(v) for k, v in (m.elements or {}).items()}, "fail_layers": int(m.fail_layers),
            "warn_layers": int(m.warn_layers), "features": int(m.features),
            "print_time_s": num(m.print_time_s), "coverage": num(m.coverage),
            # v1.6: the deviation of what prints from the model's skin (ours), None when not measured
            "deviation": None if dv is None else {k: (num(v) if isinstance(v, (int, float)) else v)
                                                  for k, v in dv.items()}}


# --------------------------------------------------------------------------- #
# v1.6: the deviation of what PRINTS from the model's skin
# --------------------------------------------------------------------------- #
# The deviation: the original STL's skin, scaled, and what printed outside that ghost mapped.  Per sampled layer: the deposit D (`review.deposit`: beads at the printed width, drops at
# their printed disc — M1, the one deposit model) against the model's section M at that height:
#   printed outside = Σ area(D − M) / Σ area(M)     left unprinted = Σ area(M − D) / Σ area(M)
#   as-printed match = Σ area(D ∩ M) / Σ area(D ∪ M) = (1 − unprinted) / (1 + outside)
#   jut = the distance of a point of D − M from M (in the layer; a layer the model lacks adds the height to the nearest
#         model layer); the largest jut and the 95th percentile of the juts by area, µm.
# All numbers ours (from the program's own deposit model, not a measurement); the app says "(est.)".
def _polygonal(g):
    """The polygons of `g` (a make_valid result may be a GeometryCollection with lines, whose boundary GEOS refuses)."""
    if g is None or g.is_empty:
        return EMPTY
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    ps = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
    return shapely.union_all(ps) if ps else EMPTY


def _boundary_points(M, step_mm: float) -> np.ndarray:
    """M's outline as points at most `step_mm` apart (the nearest-point search's targets), (N, 2)."""
    b = _polygonal(M).boundary
    L = float(b.length)
    if L <= 0:
        return shapely.get_coordinates(b)
    step = max(float(step_mm), L / 400_000.0)              # (a huge outline: coarser, never more than 400k points)
    return shapely.get_coordinates(shapely.segmentize(b, step))


def dist_outside_mm(M, xy: np.ndarray, *, step_mm: float, dz_mm: float = 0.0) -> np.ndarray:
    """Distance (mm) of points `xy` (N, 2) lying outside M to M — to its densified outline (error ≤ step / 2), with
    `dz_mm` added in quadrature (a layer the model lacks: the gap to the nearest model layer)."""
    from scipy.spatial import cKDTree
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0)
    if M is None or M.is_empty:
        return np.full(len(xy), np.inf)
    d, _ = cKDTree(_boundary_points(M, step_mm)).query(xy, k=1)
    if dz_mm:                                          # a point over the model's footprint is only the height away
        Mp = _polygonal(M)
        shapely.prepare(Mp)
        d = np.where(shapely.contains_xy(Mp, xy[:, 0], xy[:, 1]), 0.0, d)
        return np.sqrt(d * d + float(dz_mm) ** 2)
    return d


def jut_samples(E, M, *, pitch_mm: float, dz_mm: float = 0.0, max_points: int = JUT_MAX_POINTS
                ) -> tuple[np.ndarray, np.ndarray, float]:
    """(distances mm, area weights mm², largest mm) of the excess E = D − M: a grid of `pitch_mm` (coarser when E would
    take more than `max_points`) inside E, each point its distance from M; the largest also over E's vertices (a
    sliver narrower than the grid still counts)."""
    if E is None or E.is_empty or not E.area > 0:
        return np.zeros(0), np.zeros(0), 0.0
    p = max(float(pitch_mm), math.sqrt(float(E.area) / max(1, int(max_points))))
    x0, y0, x1, y1 = E.bounds
    xs = np.arange(x0 + p / 2.0, x1, p)
    ys = np.arange(y0 + p / 2.0, y1, p)
    step = p / 2.0
    vx = shapely.get_coordinates(E.boundary)
    dv = dist_outside_mm(M, vx, step_mm=step, dz_mm=dz_mm) if len(vx) else np.zeros(0)
    big = float(dv.max()) if len(dv) else 0.0
    if len(xs) and len(ys):
        X, Y = np.meshgrid(xs, ys)
        X, Y = X.ravel(), Y.ravel()
        shapely.prepare(E)
        inside = shapely.contains_xy(E, X, Y)
        X, Y = X[inside], Y[inside]
    else:
        X = Y = np.zeros(0)
    if len(X):
        d = dist_outside_mm(M, np.column_stack([X, Y]), step_mm=step, dz_mm=dz_mm)
        w = np.full(len(d), float(E.area) / len(d))      # (the grid's points share E's area)
        big = max(big, float(d.max()))
        return d, w, big
    # E thinner than the grid: its area at its vertices' mean distance
    if len(dv):
        return np.array([float(dv.mean())]), np.array([float(E.area)]), big
    return np.zeros(0), np.zeros(0), big


def _weighted_quantile(d: np.ndarray, w: np.ndarray, q: float) -> float:
    if not len(d):
        return 0.0
    o = np.argsort(d)
    cw = np.cumsum(w[o])
    i = int(np.searchsorted(cw, q * cw[-1], side="left"))
    return float(d[o][min(i, len(d) - 1)])


def deviation_from_pairs(pairs, *, line_width_mm: float, pitch_mm: Optional[float] = None) -> Optional[dict]:
    """The deviation numbers from (deposit D, model section M, weight, nearest model section, dz mm) per sampled
    height — the core of `deviation` and of *Find a size*'s check.  The nearest model section and dz are used only
    when M is empty (what prints there is all outside; its distance is to the nearest model layer, the height gap
    added).  None when the model has no area at the heights given."""
    p = float(pitch_mm) if pitch_mm else float(line_width_mm) * JUT_PITCH_LINES
    a_m = a_out = a_unp = 0.0
    ds, ws = [], []
    big = 0.0
    n = 0
    for D, M, wt, M_near, dz in pairs:
        n += 1
        D, M, M_near = _polygonal(D), _polygonal(M), _polygonal(M_near)
        wt = float(wt)
        if not M.is_empty:
            a_m += wt * float(M.area)
            a_unp += wt * float(M.difference(D).area) if not D.is_empty else wt * float(M.area)
        if D.is_empty:
            continue
        E = _polygonal(D.difference(M)) if not M.is_empty else D
        if E.is_empty or not E.area > 0:
            continue
        a_out += wt * float(E.area)
        ref, dzz = (M, 0.0) if not M.is_empty else (M_near, float(dz or 0.0))
        if ref is None or ref.is_empty:
            continue
        d, w, b = jut_samples(E, ref, pitch_mm=p, dz_mm=dzz)
        if len(d):
            ds.append(d)
            ws.append(w * wt)
        big = max(big, b)
    if not a_m > 0:
        return None
    d = np.concatenate(ds) if ds else np.zeros(0)
    w = np.concatenate(ws) if ws else np.zeros(0)
    out, unp = a_out / a_m, a_unp / a_m
    return {"largest_jut_um": round(big * 1000.0, 1), "p95_jut_um": round(_weighted_quantile(d, w, 0.95) * 1000.0, 1),
            "printed_outside": out, "left_unprinted": unp, "match": (1.0 - unp) / (1.0 + out),
            "heights": n, "pitch_um": round(p * 1000.0, 2), "line_um": round(float(line_width_mm) * 1000.0, 2)}


def _nearest_nonempty(geoms: dict, zs: dict, z: float):
    """(section, |dz|) of the non-empty model section nearest height z, else (None, 0)."""
    best = None
    for i, g in geoms.items():
        if g is not None and not g.is_empty:
            dz = abs(float(zs[i]) - float(z))
            if best is None or dz < best[1]:
                best = (g, dz)
    return best if best is not None else (None, 0.0)


def deviation(original: SectionStack, plan, *, sample_layers: int = DEVIATION_LAYERS) -> Optional[dict]:
    """How far what `plan` PRINTS (its deposit, `review.deposit`) lies from the model `original` (the scaled original's
    sections ∪ pillar drops), on about `sample_layers` layers (`review.sample_ks` of the heights either has): the
    numbers of `deviation_from_pairs` + "sampled_layers" (the plan's layer per sampled height).  Layers are paired by
    slice plane (within half a layer); a model layer the plan does not reach is all left unprinted.  None when there is
    nothing to compare."""
    from ..review import deposit, sample_ks
    if plan is None or original is None or not original.n_layers:
        return None
    h_o = float(original.layer_height_mm)
    zo = np.asarray(original.z_mm, dtype=float)
    lay = sorted(getattr(plan, "layers", []) or [], key=lambda L: L.k)
    has = {L.k for L in lay if L.polygons}
    for c in getattr(plan, "columns", []) or []:
        has.update(int(k) for k, _, _ in c.centers)
    zp = {L.k: float(L.z_mm) for L in lay}
    h = min(h_o, float(plan.profile.layer_height_mm))
    # rows: (plan layer | None, original layer | None, z)
    rows: list = []
    matched_o: set = set()
    for k in sorted(zp):
        i = int(np.argmin(np.abs(zo - zp[k]))) if len(zo) else None
        i = i if i is not None and abs(zo[i] - zp[k]) < h / 2.0 else None
        if i is not None:
            matched_o.add(i)
        rows.append((k, i, zp[k]))
    for i in range(original.n_layers):
        if i not in matched_o:
            rows.append((None, i, float(zo[i])))
    side = _side_of(original)                          # (the original's layers once per run)
    geo_o: dict = {}

    def go(i):
        if i not in geo_o:
            geo_o[i] = side.geom(original, i) if side is not None else layer_geometry(original, i)
        return geo_o[i]
    live = [r for r in rows if (r[0] is not None and r[0] in has) or (r[1] is not None and not go(r[1]).is_empty)]
    if not live:
        return None
    live.sort(key=lambda r: r[2])
    pick = [live[j] for j in sample_ks(range(len(live)), sample_layers)]
    all_o = {i: go(i) for i in range(original.n_layers)}
    zs_o = {i: float(zo[i]) for i in range(original.n_layers)}

    def pairs():
        for k, i, z in pick:
            D = deposit(plan, k) if k is not None and k in has else EMPTY
            M = go(i) if i is not None else EMPTY
            near, dz = (None, 0.0)
            if M.is_empty and not D.is_empty:
                near, dz = _nearest_nonempty(all_o, zs_o, z)
            yield D, M, 1.0, near, dz
    out = deviation_from_pairs(pairs(), line_width_mm=float(plan.profile.line_width_mm))
    if out is not None:
        out["sampled_layers"] = [k for k, _, _ in pick if k is not None]
    return out


def deviation_of(m: Any) -> Optional[dict]:
    """The deviation a `Metrics` carries (`compare` sets it when it had the candidate's slice), else None."""
    dv = getattr(m, "deviation", None)
    return dv if isinstance(dv, dict) else None


def outside_share(dv: Optional[dict]) -> Optional[float]:
    """The share (0 – 1) of what a design PRINTS that lies outside the model's skin, from a deviation's two ratios:
    "printed_outside" is the area printed outside ÷ the model's area (above 1 when a thin model is thickened) and
    "left_unprinted" the model's area left unprinted ÷ its area.  What prints inside the model is its area less the
    unprinted part, so the share is out / (out + 1 − unp).  None without a deviation; 0 when nothing prints outside.
    A reading of the two ratios only: the ranking and the limits keep using the ratios themselves."""
    if not dv:
        return None
    try:
        out, unp = float(dv["printed_outside"]), float(dv["left_unprinted"])
    except (KeyError, TypeError, ValueError):
        return None
    if not out > 0.0:
        return 0.0
    return out / (out + max(0.0, 1.0 - unp))


def deviation_rank(m: Any) -> tuple:
    """v1.6 (the deviation leads the ranking): the sort key part that goes before the volume match in
    `candidates._rank_key` — (−as-printed match, to `DEVIATION_TIE`; −1 tie step for a design without one, so a
    measured design ranks first)."""
    dv = deviation_of(m)
    if dv is None or dv.get("match") is None:
        return (1.0,)
    return (-round(float(dv["match"]) / DEVIATION_TIE) * DEVIATION_TIE,)


# --------------------------------------------------------------------------- #
# heat map
# --------------------------------------------------------------------------- #
def heatmap(original: SectionStack, candidate: SectionStack, mesh=None) -> np.ndarray:
    """Per-vertex signed distance (µm) of `mesh` (default `stack_to_mesh(candidate)`) to the original: + added, −
    removed, 0 unchanged (see the module doc).  Returns an array of len(mesh.vertices)."""
    if mesh is None:
        mesh = stack_to_mesh(candidate)
    V = np.asarray(mesh.vertices, dtype=float)
    out = np.zeros(len(V))
    if len(V) == 0 or candidate.n_layers == 0:
        return out
    b = layer_bounds_mm(candidate)
    j = np.clip(np.searchsorted(b, V[:, 2] - 1e-9 * max(1.0, float(np.abs(b).max())), side="left"), 0, len(b) - 1)
    # nearest boundary (a vertex sits on one; guard against float noise)
    jm = np.clip(j - 1, 0, len(b) - 1)
    j = np.where(np.abs(b[jm] - V[:, 2]) < np.abs(b[j] - V[:, 2]), jm, j)
    mp = _layer_map(original, candidate)
    side = _side_of(original)                          # (the original's layers once per run)

    def go(i: int):
        return side.geom(original, i) if side is not None else layer_geometry(original, i)
    nonempty_o = [i for i in range(original.n_layers) if not go(i).is_empty]
    zo = np.asarray(original.z_mm, dtype=float)
    geo_c = {}

    def gc(k: int):
        if k not in geo_c:
            geo_c[k] = layer_geometry(candidate, k) if 0 <= k < candidate.n_layers else EMPTY
        return geo_c[k]

    from ..progress import poll
    for jj in np.unique(j):
        poll()                                         # a stop point per layer: the user's stop only
        sel = np.nonzero(j == jj)[0]
        P = shapely.points(V[sel, 0], V[sel, 1])
        lo, hi = gc(int(jj) - 1), gc(int(jj))
        d_lo = shapely.distance(P, lo.boundary) if not lo.is_empty else np.full(len(sel), np.inf)
        d_hi = shapely.distance(P, hi.boundary) if not hi.is_empty else np.full(len(sel), np.inf)
        ks = np.where(d_lo <= d_hi, int(jj) - 1, int(jj))
        for kk in np.unique(ks):
            s2 = sel[ks == kk]
            Pk = shapely.points(V[s2, 0], V[s2, 1])
            i = mp.get(int(kk))
            dz = 0.0
            if i is None or go(i).is_empty:
                if not nonempty_o:
                    out[s2] = 0.0
                    continue
                zc = float(candidate.z_mm[int(min(max(kk, 0), candidate.n_layers - 1))])
                i = min(nonempty_o, key=lambda q: abs(zo[q] - zc))
                dz = abs(zo[i] - zc)
                O = go(i)
                d = shapely.distance(Pk, O)
                out[s2] = np.sqrt(d * d + dz * dz) * 1000.0
                continue
            O = go(i)
            d = shapely.distance(Pk, O.boundary)
            inside = shapely.contains_xy(O, V[s2, 0], V[s2, 1])
            out[s2] = np.where(inside, -d, d) * 1000.0
    return out


__all__ = ["compare", "elements", "exact_volumes", "heatmap", "mean_coverage", "metrics_dict", "rotational_order",
           "silhouette_mean", "surface_distance_um", "top_silhouette", "bodies", "holes_per_layer",
           "deviation", "deviation_from_pairs", "deviation_of", "outside_share", "deviation_rank", "dist_outside_mm",
           "jut_samples", "plan_is_of", "clear_side_cache", "DEVIATION_LAYERS", "DEVIATION_TIE", "SIDE_MAX_FRAMES"]
