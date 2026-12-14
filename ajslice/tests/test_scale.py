"""slicer.scale.min_printable_scale — hand-computed oracles + a second route through the real slicer filter.
v0.4 (Mike 2026-10-24 23:44): the AREA test (opening by the min trace); the oracles below are re-derived for it."""
from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh

from ajslice.io.stl import load_mesh, prepare_mesh
from ajslice.slicer.scale import SCALE_MARGIN, ScaleReport, min_printable_scale
from ajslice.slicer.slice import section_polygons


def _surviving_fraction(mesh, profile, scale, n=40) -> float:
    """Second route: scale the mesh, slice the same relative probe levels with the slicer's own
    min-trace filter, return kept / (kept + dropped) area."""
    m, _ = prepare_mesh(mesh, scale=scale)
    zs = (np.arange(n) + 0.5) / n * m.extents[2]
    st: dict = {}
    section_polygons(m, zs, min_trace_mm=profile.min_trace_mm, stats=st)
    tot = st["kept_area_mm2"] + st["dropped_area_mm2"]
    return st["kept_area_mm2"] / tot


def test_two_prisms_hand_answer(synth, prof_v02):
    """100 µm square prism (area 1/3) + 20 µm × 1 mm slab (area 2/3), 30 µm min trace.  v0.4 AREA test (Mike
    2026-10-24 23:44): the share of each contour that is ≥ min-trace thick = its opening by a 30 µm disc.
    Hand answers (scale-invariant radius r = 15 µm / s on the mesh as loaded):
    * the slab opens only when its width 20·s ≥ 30, i.e. s ≥ 1.5, and is then (almost) whole;
    * the square keeps 1 − (4 − π)·r²/a² of its area (rounded corners), a = 100 µm, while r ≤ a/2.
    → 95 % and 50 % need the slab: threshold 1.5; 30 % is the square alone at a 90 % share:
      r = a·√(0.1 / (4 − π)) → s = 15 / (100·√(0.1 / (4 − π))) = 0.43948 (v0.2–v0.3: 0.3, where any part survived)."""
    m = load_mesh(synth("SYNTH_minscale_two_prisms"))
    r95 = min_printable_scale(m, prof_v02)
    assert isinstance(r95, ScaleReport)
    assert r95.threshold_scale == pytest.approx(1.5, rel=2e-3)
    assert r95.scale == pytest.approx(1.5 * (1 + SCALE_MARGIN), rel=2e-3)
    assert r95.height_mm == pytest.approx(r95.scale * 0.2)
    assert r95.achieved_fraction >= 0.95
    sq_share_at_1 = 1.0 - (4.0 - math.pi) * 15.0 ** 2 / 100.0 ** 2            # the slab (20 µm) is closed at ×1
    assert r95.fraction_at_scale_1 == pytest.approx(sq_share_at_1 / 3.0, rel=3e-3)
    assert r95.n_contours == 80 and r95.n_probe_layers == 40 and r95.survive_fraction == 0.95
    assert min_printable_scale(m, prof_v02, survive_fraction=0.5).threshold_scale == pytest.approx(1.5, rel=2e-3)
    r30 = min_printable_scale(m, prof_v02, survive_fraction=0.3)
    want = 15.0 / (100.0 * math.sqrt(0.1 / (4.0 - math.pi)))
    assert r30.threshold_scale == pytest.approx(want, rel=5e-3)
    # second route: the slicer's own filter keeps whole contours, so it is ≥ the area test
    assert _surviving_fraction(m, prof_v02, r95.scale) == pytest.approx(1.0)
    assert _surviving_fraction(m, prof_v02, 0.98 * r95.threshold_scale) == pytest.approx(1 / 3, rel=1e-6)


def test_area_test_needs_most_of_a_wall_thick_not_just_one_spot(prof_v02):
    """Mike 2026-10-24 23:44 (the vase): a ring whose wall is 20 µm wide all round except one 40 µm spot passes the
    v0.3 per-contour test as soon as the spot is 30 µm wide (×0.75), but most of its area is still too thin —
    the area test waits until the 20 µm wall is 30 µm thick (×1.5)."""
    import shapely
    from shapely.geometry import Polygon
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    w = (20.0 + 20.0 * np.maximum(0.0, np.cos(th)) ** 40) / 1000.0
    outer = np.column_stack([(0.4 + w / 2) * np.cos(th), (0.4 + w / 2) * np.sin(th)])
    inner = np.column_stack([(0.4 - w / 2) * np.cos(th), (0.4 - w / 2) * np.sin(th)])[::-1]
    poly = Polygon(outer, [inner])
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    V, F, idx = [], [], {}

    def vid(x, y, z):
        key = (round(x, 12), round(y, 12), z)
        if key not in idx:
            idx[key] = len(V)
            V.append((x, y, z))
        return idx[key]
    for tri in tris:
        a, b, c = np.asarray(tri.exterior.coords)[:3]
        F.append((vid(*a, 0.0), vid(*c, 0.0), vid(*b, 0.0)))
        F.append((vid(*a, 0.1), vid(*b, 0.1), vid(*c, 0.1)))
    for ring in (outer, inner):
        for i in range(len(ring)):
            p, q = ring[i], ring[(i + 1) % len(ring)]
            F += [(vid(*p, 0.0), vid(*q, 0.0), vid(*q, 0.1)), (vid(*p, 0.0), vid(*q, 0.1), vid(*p, 0.1))]
    mesh = trimesh.Trimesh(np.asarray(V), np.asarray(F), process=True)
    trimesh.repair.fix_normals(mesh)
    r = min_printable_scale(mesh, prof_v02)
    assert r.threshold_scale == pytest.approx(1.5, rel=0.01)
    assert r.fraction_at_scale_1 < 0.2


def test_cylinder_analytic(synth, prof_v02):
    """Ø60 µm 64-gon: inscribed diameter = 60·cos(π/64) µm → threshold 30 / that = 0.50060."""
    r = min_printable_scale(load_mesh(synth("SYNTH_cyl_vertical_d60_h400")), prof_v02)
    assert r.threshold_scale == pytest.approx(0.5 / math.cos(math.pi / 64), rel=2e-3)
    assert r.fraction_at_scale_1 == pytest.approx(1.0, abs=1e-3)          # a disc is open: only the 64-gon's corners


def test_curve_monotone_and_bounds(synth, prof_v02):
    m = load_mesh(synth("SYNTH_minscale_two_prisms"))
    r = min_printable_scale(m, prof_v02)
    fr = [f for _, f in r.curve]
    assert len(r.curve) >= 12 and all(b >= a for a, b in zip(fr, fr[1:]))
    assert [s for s, _ in r.curve] == sorted(s for s, _ in r.curve)
    hi = min_printable_scale(m, prof_v02, scale_bounds=(0.1, 1.0))      # 1.5 is out of reach
    assert hi.scale is None and hi.height_mm is None and any("not reached" in n for n in hi.notes)
    lo = min_printable_scale(m, prof_v02, scale_bounds=(2.0, 10.0))     # already fine at 2
    assert lo.scale == 2.0 and any("below the lower bound" in n for n in lo.notes)
    with pytest.raises(ValueError):
        min_printable_scale(m, prof_v02, survive_fraction=0.0)
    full = min_printable_scale(m, prof_v02, survive_fraction=1.0)       # corners: 100 % only where r → 0
    assert full.scale is None or full.scale > 100.0


def test_degenerate_meshes_do_not_raise(synth, prof_v02):
    flat = min_printable_scale(load_mesh(synth("SYNTH_flat_square_1mm")), prof_v02)
    assert flat.scale is None and any("zero-height" in n for n in flat.notes)
    empty = min_printable_scale(trimesh.Trimesh(), prof_v02)
    assert empty.scale is None and any("empty mesh" in n for n in empty.notes)
    tiny = min_printable_scale(load_mesh(synth("SYNTH_tiny_cyl_d6_h40")), prof_v02)
    assert tiny.fraction_at_scale_1 == 0.0
    assert tiny.threshold_scale == pytest.approx(5.0 / math.cos(math.pi / 64), rel=2e-3)
    opened = min_printable_scale(load_mesh(synth("SYNTH_open_strip_cyl_d60_h400")), prof_v02)
    assert opened.scale is None and any("no closed contours" in n for n in opened.notes)


def _area_fraction(mesh, profile, scale, n=40) -> float:
    """The area test itself at one scale (probe sections of the mesh as loaded, `scale._OpenedArea`)."""
    from ajslice.slicer.scale import _OpenedArea
    zs = mesh.bounds[0, 2] + (np.arange(n) + 0.5) / n * mesh.extents[2]
    polys = [p for kept, _ in section_polygons(mesh, zs, min_trace_mm=0.0) for p in kept if p.area > 0]
    return _OpenedArea(polys, profile.min_trace_mm)(scale)


def test_eiffel_min_scale(eiffel_stl, prof_v02):
    """Reported for the record (40 probes): v0.4 area test ≈ 0.1099 × the STL as loaded (121 mm) → ≈ 13.3 mm tall
    (v0.2–v0.3 per-contour test: 0.1009 → 12.2 mm; the lattice struts must now be min-trace thick over most of
    their area, not just somewhere)."""
    m = load_mesh(eiffel_stl)
    r = min_printable_scale(m, prof_v02)
    assert r.source_height_mm == pytest.approx(120.944, rel=1e-4)
    assert r.scale == pytest.approx(0.1099, rel=0.01) and r.height_mm == pytest.approx(13.3, rel=0.01)
    assert r.fraction_at_scale_1 == pytest.approx(1.0, abs=2e-3) and r.achieved_fraction >= 0.95
    assert _surviving_fraction(m, prof_v02, r.scale) >= 0.95              # the slicer keeps whole contours: ≥
    assert _area_fraction(m, prof_v02, 0.98 * r.threshold_scale) < 0.95  # just below: the area test fails
    assert any(n.startswith("limits:") for n in r.notes)
