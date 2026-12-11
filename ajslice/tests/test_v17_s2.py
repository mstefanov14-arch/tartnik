"""
v1.7 WP-S2: the optimizer's scoring computes the ORIGINAL's side once per run, not once per candidate, and every score
stays the same bit for bit.  `metrics.compare(original, candidate)` registers its original; its layer geometries and
front / side intervals, its voxel grid, voxel surface, surface samples and their k-d tree, and its top raster are kept
while that original lives (a weak reference) — one original at a time, at most `SIDE_MAX_FRAMES` grids of each kind.
The surface distance no longer queries a point that is itself one of the other surface's samples (its distance is 0
exactly).  SYNTHETIC stacks built here only (never Mike's models); counts of work are asserted, never seconds.
"""
from __future__ import annotations

import gc
import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.optimize import metrics as MT
from ajslice.optimize import stack as ST
from ajslice.optimize.contracts import PillarSpec, SectionStack


@pytest.fixture(scope="module")
def lfp() -> ProcessProfile:
    return ProcessProfile.from_nozzle("300-LFP")


@pytest.fixture(autouse=True)
def _fresh_side():
    MT.clear_side_cache()
    yield
    MT.clear_side_cache()


def _ring(k: int, n: int, grow: float = 0.0, notch: bool = False):
    t = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    r = 0.30 + 0.05 * k / n + 0.01 * np.sin(5 * t + 0.1 * k) + grow
    g = shapely.Polygon(np.c_[r * np.cos(t), r * np.sin(t)]).difference(Point(0, 0).buffer(0.12))
    if notch:
        g = g.difference(box(0.2, -0.05, 0.6, 0.05))
    return g


def _original(n: int = 40) -> SectionStack:
    h = 0.002
    pil = [PillarSpec("p", 5, [(0.5, 0.0)] * 20, 0.015)]       # pillar drops: layer_geometry unions them in
    return SectionStack([_ring(k, n) for k in range(n)], [(k + 0.5) * h for k in range(n)], h, "orig", pillars=pil)


def _candidates(o: SectionStack) -> list:
    """Three candidates on the original's grid (most layers the original's own objects, as operators leave them) and
    one on another grid (the voxel route) and one wider (another voxel frame)."""
    n, h = o.n_layers, o.layer_height_mm
    c1 = SectionStack([_ring(k, n, 0.01) if k < 10 else o.sections[k] for k in range(n)], o.z_mm, h, "c1",
                      pillars=o.pillars)
    c2 = SectionStack([_ring(k, n, notch=True) if 20 <= k < 30 else o.sections[k] for k in range(n)], o.z_mm, h, "c2")
    c3 = SectionStack([s.buffer(0.004) for s in o.sections], o.z_mm, h, "c3", pillars=o.pillars)
    h2 = h * 2
    c4 = SectionStack([_ring(2 * k, n) for k in range(n // 2)], [(k + 0.5) * h2 for k in range(n // 2)], h2, "c4")
    c5 = SectionStack([s.union(box(0.5, -0.1, 0.9, 0.1)) if k < 5 else s for k, s in enumerate(o.sections)],
                      o.z_mm, h, "c5", pillars=o.pillars)
    return [c1, c2, c3, c4, c5]


def _old_surface_distance(A, B, frame):
    """1.6.0's `surface_distance_um`, verbatim (the reference)."""
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree
    if not A.any() and not B.any():
        return 0.0, 0.0
    if not A.any() or not B.any():
        return math.inf, math.inf
    st = np.zeros((3, 3, 3), dtype=bool)
    st[1, 1, :] = st[1, :, 1] = st[:, 1, 1] = True
    sA = A & ~binary_erosion(A, structure=st, border_value=0)
    sB = B & ~binary_erosion(B, structure=st, border_value=0)
    if np.array_equal(sA, sB):
        return 0.0, 0.0
    scale = np.array([frame["dz"], frame["pitch"], frame["pitch"]])

    def pts(s):
        idx = np.argwhere(s)
        if len(idx) > MT.DIST_MAX_POINTS:
            idx = idx[:: int(math.ceil(len(idx) / MT.DIST_MAX_POINTS))]
        return idx * scale

    pa, pb = pts(sA), pts(sB)
    da, _ = cKDTree(pb).query(pa, k=1)
    db, _ = cKDTree(pa).query(pb, k=1)
    mean = (float(da.sum()) + float(db.sum())) / (len(da) + len(db))
    return mean * 1000.0, max(float(da.max()), float(db.max())) * 1000.0


def _raw(m) -> dict:
    return {k: repr(v) for k, v in sorted(vars(m).items())}


def _reference(o, c, lfp, monkeypatch, **kw):
    """compare() as 1.6.0 computed it: nothing cached, the old surface distance."""
    with monkeypatch.context() as mp:
        mp.setattr(MT, "_surface_distance", lambda A, B, frame, fa: _old_surface_distance(A, B, frame))
        MT.clear_side_cache()
        m = MT.compare(o, c, profile=lfp, **kw)
        MT.clear_side_cache()
    return m


# --------------------------------------------------------------------------- #
# the scores: the same bit for bit
# --------------------------------------------------------------------------- #
def test_scores_are_bit_for_bit_the_old_ones_over_a_run(lfp, monkeypatch):
    o = _original()
    cs = _candidates(o)
    ref = [_raw(_reference(o, c, lfp, monkeypatch)) for c in cs]
    got = [_raw(MT.compare(o, c, profile=lfp)) for c in cs]        # one run: the original's side reused
    again = [_raw(MT.compare(o, c, profile=lfp)) for c in reversed(cs)][::-1]
    assert got == ref
    assert again == ref
    assert MT._side_of(o) is not None                             # (the run's original is the cached one)


@pytest.mark.parametrize("cap", [MT.DIST_MAX_POINTS, 997, 50])
def test_surface_distance_skips_only_points_that_are_zero(cap, monkeypatch):
    """With and without the stride (DIST_MAX_POINTS) the distances equal the old all-points query bit for bit."""
    monkeypatch.setattr(MT, "DIST_MAX_POINTS", cap)
    o = _original()
    for c in _candidates(o)[:3] + _candidates(o)[4:]:
        fr = ST.voxel_frame([o, c], profile=None)
        A, B = ST.voxelize(o, fr).occ, ST.voxelize(c, fr).occ
        old = _old_surface_distance(A, B, fr)
        fa: dict = {}
        assert MT._surface_distance(A, B, fr, fa) == old
        assert MT._surface_distance(A, B, fr, fa) == old            # (the cached entry, second use)
        assert MT.surface_distance_um(A, B, fr) == old
        assert MT._surface_distance(B, A, fr, None) == _old_surface_distance(B, A, fr)
    empty = np.zeros((3, 4, 5), dtype=bool)
    full = empty.copy()
    full[1, 1:3, 1:4] = True
    fr = {"dz": 0.002, "pitch": 0.01}
    assert MT._surface_distance(empty, empty, fr, {}) == (0.0, 0.0)
    assert MT._surface_distance(full, empty, fr, {}) == (math.inf, math.inf)
    assert MT._surface_distance(full, full.copy(), fr, {}) == (0.0, 0.0)


def test_deviation_and_heatmap_unchanged_by_the_cache(lfp, monkeypatch):
    from ajslice.pipeline import slice_sections
    o = _original(24)
    cs = _candidates(o)
    res = slice_sections(cs[0], lfp)
    ref = _reference(o, cs[0], lfp, monkeypatch, result=res)
    ref_heat = [MT.heatmap(o, c) for c in cs]                     # (no original registered: nothing cached)
    assert MT._side_of(o) is None
    m = MT.compare(o, cs[0], profile=lfp, result=res)
    assert MT.deviation_of(m) is not None and MT.deviation_of(m) == MT.deviation_of(ref)
    assert _raw(m) == _raw(ref)
    for c, h0 in zip(cs, ref_heat):
        assert np.array_equal(MT.heatmap(o, c), h0)


# --------------------------------------------------------------------------- #
# the work: the original's side once per run
# --------------------------------------------------------------------------- #
def test_the_originals_side_is_computed_once_per_run(lfp, monkeypatch):
    o = _original()
    cs = [c for c in _candidates(o) if MT.same_grid(o, c)]
    seen = {"vox": [], "geom_o": 0, "trees": 0, "erosions": 0}
    real_vox, real_lg = MT.voxelize, ST.layer_geometry

    def vox(stack, frame, *a, **k):
        seen["vox"].append(stack.name)
        return real_vox(stack, frame, *a, **k)

    def lg(stack, k):
        if stack is o:
            seen["geom_o"] += 1
        return real_lg(stack, k)
    import scipy.spatial
    real_tree = scipy.spatial.cKDTree

    class Tree(real_tree):
        def __init__(self, *a, **k):
            seen["trees"] += 1
            super().__init__(*a, **k)
    real_surf = MT._voxel_surface

    def surf(A):
        seen["erosions"] += 1
        return real_surf(A)
    monkeypatch.setattr(MT, "voxelize", vox)
    monkeypatch.setattr(MT, "layer_geometry", lg)
    monkeypatch.setattr(scipy.spatial, "cKDTree", Tree)
    monkeypatch.setattr(MT, "_voxel_surface", surf)
    runs = len(ST.layer_runs(o))
    cs = cs + [cs[-1], cs[-1]]                                   # (two more candidates on one grid: the cache hits)
    old_geom = 0
    for c in cs:                                                 # 1.6.0's work: nothing kept between candidates
        MT.clear_side_cache()
        MT.compare(o, c, profile=lfp, with_elements=False)
    old_geom, old_vox = seen["geom_o"], seen["vox"].count("orig")
    for key in seen:
        seen[key] = [] if key == "vox" else 0
    MT.clear_side_cache()
    for c in cs:                                                 # one run
        MT.compare(o, c, profile=lfp, with_elements=False)
    frames = [MT._frame_key(ST.voxel_frame([o, c], profile=lfp)) for c in cs]
    distinct = len(set(frames))
    assert distinct < len(cs)
    # the original is voxelized once per voxel grid (here no grid comes back after two others), each candidate once
    assert seen["vox"].count("orig") == distinct and old_vox == len(cs), (seen, old_vox)
    assert sorted(x for x in seen["vox"] if x != "orig") == sorted(c.name for c in cs)
    assert seen["erosions"] <= distinct + len(cs)                 # one surface per candidate, one per original grid
    # the original's layers: each at most once for the exact overlap; the top raster once per raster grid
    assert seen["geom_o"] <= o.n_layers + distinct * runs and seen["geom_o"] < old_geom, (seen, old_geom)
    # k-d trees: at most one per candidate and one per original grid (1.6.0: two per candidate)
    assert seen["trees"] <= len(cs) + distinct, seen


def test_a_candidate_on_the_originals_layers_queries_only_what_differs(lfp, monkeypatch):
    """Most of a candidate's surface is the original's: those points are 0 exactly and are not queried."""
    o = _original()
    c = _candidates(o)[1]                                         # 10 of 40 layers notched
    fr = ST.voxel_frame([o, c], profile=lfp)
    A, B = ST.voxelize(o, fr).occ, ST.voxelize(c, fr).occ
    asked = []
    import scipy.spatial

    class Tree(scipy.spatial.cKDTree):
        def query(self, x, *a, **k):
            asked.append(len(x))
            return super().query(x, *a, **k)
    monkeypatch.setattr(scipy.spatial, "cKDTree", Tree)
    n_a, n_b = int(MT._voxel_surface(A).sum()), int(MT._voxel_surface(B).sum())
    assert MT._surface_distance(A, B, fr, {}) == _old_surface_distance(A, B, fr)
    old_asked = asked[-2:]                                        # (the reference queries every point)
    assert sum(old_asked) == n_a + n_b, (old_asked, n_a, n_b)
    del asked[:]
    MT._surface_distance(A, B, fr, {})
    assert 0 < sum(asked) < 0.5 * (n_a + n_b), (asked, n_a, n_b)


# --------------------------------------------------------------------------- #
# the cache: ends with its original, bounded, never stale
# --------------------------------------------------------------------------- #
def test_the_cache_ends_with_its_original_and_holds_one(lfp):
    o = _original(12)
    cs = _candidates(o)
    MT.compare(o, cs[0], profile=lfp, with_elements=False)
    assert MT._SIDE is not None and MT._side_of(o) is not None
    o2 = _original(12)
    MT.compare(o2, cs[0], profile=lfp, with_elements=False)
    assert MT._side_of(o) is None and MT._side_of(o2) is not None      # one original at a time
    del o2
    gc.collect()
    assert MT._SIDE is None                                       # the original collected: its side is gone


def test_the_cache_keeps_at_most_two_grids_of_each_kind(lfp):
    o = _original(12)
    for w in (0.1, 0.2, 0.3, 0.4, 0.5):                            # five different voxel frames and top rasters
        c = SectionStack([s.union(box(0.3, -0.02, 0.3 + w, 0.02)) for s in o.sections], o.z_mm, o.layer_height_mm,
                         f"w{w}")
        MT.compare(o, c, profile=lfp, with_elements=False)
        side = MT._side_of(o)
        kinds = [k[0] for k in side.frames]
        assert kinds.count("vox") <= MT.SIDE_MAX_FRAMES and kinds.count("top") <= MT.SIDE_MAX_FRAMES, kinds
    assert MT.SIDE_MAX_FRAMES == 2


def test_an_original_changed_in_place_is_never_served_from_the_cache(lfp, monkeypatch):
    o = _original(16)
    c = _candidates(o)[2]
    MT.compare(o, c, profile=lfp)
    o.sections[3] = o.sections[3].buffer(0.02)                    # (operators never do this; the cache must not care)
    o.__dict__.pop("_runs_cache", None)
    o.__dict__.pop("_elements_cache", None)
    got = _raw(MT.compare(o, c, profile=lfp))
    assert got == _raw(_reference(o, c, lfp, monkeypatch))


def test_cached_arrays_are_read_only(lfp):
    o = _original(12)
    c = _candidates(o)[0]
    MT.compare(o, c, profile=lfp, with_elements=False)
    f = [v for k, v in MT._side_of(o).frames.items() if k[0] == "vox"][0]
    for key in ("occ", "surf", "idx", "sel"):
        with pytest.raises(ValueError):
            f[key][(0,) * f[key].ndim] = 1
