"""Shared, cached threshold fixtures for the slicer-side tests (Tartnik 1.7, WP-T2), and the tests of those fixtures.

Mike's decisions of 2026-11-12 19:30 (D-121, `docs/v1.7/INPUTS_NEEDED_NOW.md` Part 0):
* T-a: threshold fixtures (cones and slopes near the critical angle) at 20 layers instead of 50, same angle and layer
  height; one 50-layer twin of each behaviour in `nightly`.
* T-c: assertions on seconds become assertions on counts of work (`SliceResult.work`).
* T-d: a shared cached run; a blind file keeps its own mesh builder and its own assertions.

`sliced_cone(...)` is the one place the cone of `test_pipeline.py` and `test_support.py` is sliced: both files build
the same mesh (the same `_revolve` / `_cone` code, kept here), slice it with the same options through
`cachekit.cached_slice`, and so share one stored result (`AJSLICE_TEST_CACHE=off` computes it fresh each time).
Every mesh here is SYNTHETIC (a test fixture, not data).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh

from ajslice.tests import cachekit as K

LAYER_UM = 2.0          # prof_v02's layer height: the cones' heights below are whole numbers of these layers
SHORT_LAYERS = 20       # T-a (process rule, design rule): threshold fixtures at 20 layers
FULL_LAYERS = 50        # the 1.6.0 size (h = 0.1 mm at 2 µm), kept as the nightly twins


def revolve(profile_rz, n_sec: int = 128) -> trimesh.Trimesh:
    """Closed solid of revolution of a closed (r, z) polygon (mm, all r > 0) about Z — the builder of
    `test_pipeline.py` / `test_support.py`, byte for byte the same mesh."""
    P = list(profile_rz)
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = [(r * math.cos(p), r * math.sin(p), z) for r, z in P for p in phis]
    F = []
    for j in range(len(P)):
        j2 = (j + 1) % len(P)
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c, d = j * n_sec + i, j * n_sec + i2, j2 * n_sec + i2, j2 * n_sec + i
            F += [(a, b, c), (a, c, d)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def cone_mesh(angle_deg, width_um, layers: int = SHORT_LAYERS, r0: float = 0.3, n_sec: int = 128,
              layer_um: float = LAYER_UM) -> trimesh.Trimesh:
    """Frustum wall leaning OUTWARD at angle_deg, horizontal width width_um, inner radius r0 at z = 0, `layers`
    layers of `layer_um` tall (50 layers at 2 µm is the 1.6.0 cone, h = 0.1 mm)."""
    h = layers * layer_um / 1000.0
    c, w = 1.0 / math.tan(math.radians(angle_deg)), width_um / 1000.0
    return revolve([(r0, 0.0), (r0 + w, 0.0), (r0 + w + h * c, h), (r0 + h * c, h)], n_sec)


def sliced_cone(profile, angle_deg, width_um=50, layers: int = SHORT_LAYERS, n_sec: int = 128, name: str = "cone"):
    """The cone sliced with `slice_mesh_obj(..., name=name, center_xy=False, workers=1)`, through the test cache
    (T-d).  One worker, as `test_support.py` always sliced it; that one and two workers give the same file is
    `blind/test_v03_r5_speed.py`'s test."""
    return K.cached_slice(cone_mesh(angle_deg, width_um, layers, n_sec=n_sec), profile,
                          name=name, center_xy=False, workers=1)


BOWL30 = "SYNTH_bowl30_w50_h100"


def sliced_bowl30(synth, profile):
    """`slice_stl(SYNTH_bowl30_w50_h100, profile, workers=1)` through the test cache (T-d): the 30° bowl was sliced
    9 times in 5 files at 1.6.0 (`docs/qa/TIMINGS_v1.6.0.md` §4); `test_pipeline.py`, `test_support.py` and
    `test_render.py` now share one stored result (calls with a progress callback, a cancel token or a patched pool
    cannot be cached and still slice it themselves)."""
    return K.cached_slice(synth(BOWL30), profile, workers=1)


# --------------------------------------------------------------------------- the fixtures themselves
def test_the_short_cone_is_the_old_cone_cut_at_20_layers(prof_v02):
    """T-a keeps angle, width, radius and layer height: the 20-layer cone is the 50-layer one's lower 40 µm."""
    full, short = cone_mesh(35, 50, FULL_LAYERS), cone_mesh(35, 50, SHORT_LAYERS)
    assert full.bounds[1][2] == pytest.approx(0.1) and short.bounds[1][2] == pytest.approx(0.04)
    base = lambda m: np.unique(np.round(m.vertices[np.isclose(m.vertices[:, 2], 0.0)], 12), axis=0)  # noqa: E731
    assert np.array_equal(base(short), base(full))                          # the same foot: same radius and width
    assert full.is_watertight and short.is_watertight
    # the 1.6.0 developer of test_pipeline / test_support gives the very same mesh: the cache is shared by the files
    from ajslice.tests.test_pipeline import _cone as pipeline_cone
    from ajslice.tests.test_support import _cone as support_cone
    for build in (pipeline_cone, support_cone):
        old = build(35, 50)
        assert np.array_equal(old.vertices, full.vertices) and np.array_equal(old.faces, full.faces)
        old = build(35, 50, h=0.04)
        assert np.array_equal(old.vertices, short.vertices) and np.array_equal(old.faces, short.faces)


def test_a_cached_cone_is_the_fresh_slice(prof_v02, monkeypatch, tmp_path):
    """The stored result is the result: fingerprint, flags and work counts equal a fresh slice (the 60° cone, fast)."""
    from ajslice import pipeline
    fresh = pipeline.slice_mesh_obj(cone_mesh(60, 50), prof_v02, name="cone", center_xy=False, workers=1)
    monkeypatch.setenv("AJSLICE_TEST_CACHE", str(tmp_path / "cache"))
    K.STATS.clear()
    first, again = sliced_cone(prof_v02, 60), sliced_cone(prof_v02, 60)
    assert K.STATS["slice:miss"] == 1 and K.STATS["slice:hit"] == 1
    for r in (first, again):
        assert K.fingerprint(r) == K.fingerprint(fresh)
        assert r.summary()["work"] == fresh.summary()["work"]
        assert len(r.plan.layers) == SHORT_LAYERS
