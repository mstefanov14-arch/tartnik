"""Synthetic-STL tests for io.stl, slicer.slice, slicer.classify, slicer.overhang."""
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from ajslice.io.stl import load_mesh, mesh_report, prepare_mesh, repair_if_needed, split_components
from ajslice.model import BuildPlan, Severity
from ajslice.rules.constraints import run_all_checks
from ajslice.slicer import (classify, column_lean_report, is_thinner_than, layer_heights,
                            mesh_overhang, slice_mesh)
from ajslice.slicer.classify import wall_centrelines
from ajslice.slicer.fill import raster_fill


def _plan(name, prof, layers, res):
    return BuildPlan(name, prof, layers=layers, columns=res.columns, paths=res.paths)


# --------------------------------------------------------------------------- #
# io.stl
# --------------------------------------------------------------------------- #
def test_load_and_report(cyl_vertical_stl):
    m = load_mesh(cyl_vertical_stl)
    rep = mesh_report(m)
    assert rep["watertight"] and rep["winding_consistent"]
    assert rep["n_components"] == 1 and rep["largest_component_fraction"] == 1.0
    assert rep["volume"] == pytest.approx(math.pi * 0.03 ** 2 * 0.4, rel=0.02)


def test_prepare_mesh_scales_and_centres(cyl_60deg_stl):
    m = load_mesh(cyl_60deg_stl)
    out, note = prepare_mesh(m, target_height_mm=0.2)
    lo, hi = out.bounds
    assert hi[2] == pytest.approx(0.2) and lo[2] == pytest.approx(0.0)
    assert (lo[0] + hi[0]) == pytest.approx(0.0, abs=1e-9)
    assert (lo[1] + hi[1]) == pytest.approx(0.0, abs=1e-9)
    assert "scaled" in note
    # original untouched
    assert m.bounds[1][2] != pytest.approx(0.2)
    with pytest.raises(ValueError):
        prepare_mesh(m, target_height_mm=0.2, scale=2.0)


def test_split_components_drops_stray_shell(multi_shell_stl):
    m = load_mesh(multi_shell_stl)
    assert mesh_report(m)["n_components"] == 2
    kept, notes = split_components(m)
    assert mesh_report(kept)["n_components"] == 1
    assert notes and "dropped 1 tiny shell" in notes[0]


def test_repair_noop_on_watertight(ring_stl):
    m = load_mesh(ring_stl)
    out, notes = repair_if_needed(m)
    assert out is m and notes == []


def test_repair_reports_open_mesh(cyl_vertical_stl):
    m = load_mesh(cyl_vertical_stl)
    m.update_faces(np.arange(len(m.faces)) != 0)   # punch a hole
    assert not m.is_watertight
    out, notes = repair_if_needed(m)
    assert notes and out.is_watertight


# --------------------------------------------------------------------------- #
# slice_mesh
# --------------------------------------------------------------------------- #
def test_layer_heights_mid_layer():
    h = layer_heights(0.0, 0.01, 0.002)
    assert np.allclose(h, [0.001, 0.003, 0.005, 0.007, 0.009])


def test_slice_vertical_cylinder(cyl_vertical_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_vertical_stl))
    layers = slice_mesh(m, profile_300)
    assert len(layers) == 200
    assert [L.k for L in layers] == list(range(200))
    assert all(len(L.polygons) == 1 for L in layers)
    assert layers[0].z_mm == pytest.approx(0.001)
    p = layers[100].polygons[0]
    assert p.area == pytest.approx(math.pi * 0.03 ** 2, rel=0.02)
    assert p.is_valid and p.exterior.is_ccw


def test_slice_handles_empty_planes(cyl_vertical_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_vertical_stl))
    layers = slice_mesh(m, profile_300, z0=0.0, z1=0.5, n_layers=50)   # top 10 planes miss the mesh
    assert len(layers) == 50
    assert all(L.polygons == [] for L in layers[40:])
    assert all(L.dropped_subtrace == 0 for L in layers)


def test_subtrace_fin_is_dropped_and_counted(fin_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(fin_stl))
    layers = slice_mesh(m, profile_300, n_layers=3)
    assert all(L.polygons == [] and L.dropped_subtrace == 1 for L in layers)
    res = classify(layers, profile_300)
    assert res.columns == [] and res.paths == []


def test_is_thinner_than():
    from shapely.geometry import box
    assert is_thinner_than(box(0, 0, 1, 0.02), 0.03)
    assert not is_thinner_than(box(0, 0, 1, 0.1), 0.03)
    assert is_thinner_than(box(0, 0, 1, 0.1), 0.1)      # exactly the width counts as thin


# --------------------------------------------------------------------------- #
# classify: pillars + lean
# --------------------------------------------------------------------------- #
def test_vertical_cylinder_one_column(cyl_vertical_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_vertical_stl))
    layers = slice_mesh(m, profile_300)
    res = classify(layers, profile_300)
    assert len(res.columns) == 1 and res.paths == []
    c = res.columns[0]
    assert c.id == "P000" and c.layer_name == "PILLAR_P000"
    assert len(c.centers) == 200 and c.k_start == 0 and c.k_end == 200
    assert c.min_lean_deg == pytest.approx(90.0, abs=1.0)
    # R1 (process rule): one drop per layer, arc radius = droplet/2; the modelled width is reported
    # v1.6 D1 (2026-11-10): ArcR = d/2 + (D − line)/2 so the drop prints D (M1's drop model): 15 + (60 − 55)/2 = 17.5 µm
    # for a Ø60 µm pillar (was D/2 = 30 µm, which prints 85 µm under M1)
    assert c.radius_mm == pytest.approx(0.0175, rel=0.01)
    assert res.strut_width_mm[c.id] == pytest.approx(0.06, rel=0.01)
    assert not any(f.code == "STRUT_WIDTH" and f.feature_id == c.id for f in res.flags)   # printed == modelled
    assert all(abs(x) < 1e-6 and abs(y) < 1e-6 for _, x, y in c.centers)
    plan = _plan("cyl_v", profile_300, layers, res)
    flags = run_all_checks(plan)
    assert not [f for f in flags if f.severity == Severity.FAIL]
    assert plan.predicted_features() == 200


def test_tilted_60_lean_within_1deg(cyl_60deg_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_60deg_stl))
    layers = slice_mesh(m, profile_300)
    res = classify(layers, profile_300)
    assert len(res.columns) == 1
    c = res.columns[0]
    n = len(c.lean_deg)
    mid = c.lean_deg[n // 5: -n // 5]            # exclude the obliquely clipped ends
    assert float(np.median(c.lean_deg)) == pytest.approx(60.0, abs=1.0)
    assert min(mid) == pytest.approx(60.0, abs=1.0) and max(mid) == pytest.approx(60.0, abs=1.0)
    # drift is purely along +x (rotation about Y)
    assert all(abs(y) < 1e-6 for _, _, y in c.centers)
    rep = column_lean_report(res.columns, profile_300.critical_angle_deg, profile_300.layer_height_mm)
    assert rep[0]["id"] == "P000" and rep[0]["ok"] is True and rep[0]["drift_um"] > 100
    plan = _plan("cyl_60", profile_300, layers, res)
    assert not [f for f in run_all_checks(plan) if f.severity == Severity.FAIL]


def test_tilted_30_fails_critical_40(cyl_30deg_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_30deg_stl))
    layers = slice_mesh(m, profile_300)
    res = classify(layers, profile_300)
    assert len(res.columns) == 1
    c = res.columns[0]
    assert float(np.median(c.lean_deg)) == pytest.approx(30.0, abs=1.0)
    assert c.min_lean_deg < profile_300.critical_angle_deg
    plan = _plan("cyl_30", profile_300, layers, res)
    flags = run_all_checks(plan)
    fails = [f for f in flags if f.severity == Severity.FAIL and f.code == "ANGLE"]
    assert fails and all(f.feature_id == "P000" for f in fails)
    assert "ANGLE" in c.flags
    # per-layer drift at 30° = dz/tan30 = 3.46 µm > 50 % of the 60 µm footprint? no → no OVERLAP warn
    assert not [f for f in flags if f.code == "OVERLAP"]


def test_tracking_tolerates_one_missing_layer(cyl_vertical_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_vertical_stl))
    layers = slice_mesh(m, profile_300, n_layers=20)
    layers[10].polygons = []                      # simulate a dropped layer
    res = classify(layers, profile_300)
    assert len(res.columns) == 1 and len(res.columns[0].centers) == 19
    layers[11].polygons = []                      # two in a row → new column
    res = classify(layers, profile_300)
    assert [c.id for c in res.columns] == ["P000", "P001"]


# --------------------------------------------------------------------------- #
# classify: walls
# --------------------------------------------------------------------------- #
def test_wall_one_path_per_layer(wall_stl, profile_wall):
    m, _ = prepare_mesh(load_mesh(wall_stl))
    layers = slice_mesh(m, profile_wall, n_layers=5)
    res = classify(layers, profile_wall)
    assert res.columns == []
    walls = [p for p in res.paths if p.kind == "wall"]
    assert len(walls) == 5 and len(res.paths) == 5
    for p in walls:
        assert not p.closed and p.layer_name == "PATH" and all(b == 0 for b in p.bulges)
        ls = LineString(p.vertices)
        assert ls.length == pytest.approx(0.9, abs=0.08)           # 1 mm minus ~w/2 at each end
        assert all(abs(y) < 0.005 for _, y in p.vertices)          # on the centreline y=0
    assert _plan("wall", profile_wall, layers, res).predicted_features() == 5


def test_wall_centreline_follows_an_arc():
    R, w = 0.5, 0.08
    th = np.linspace(0, math.pi, 80)
    outer = [((R + w / 2) * math.cos(a), (R + w / 2) * math.sin(a)) for a in th]
    inner = [((R - w / 2) * math.cos(a), (R - w / 2) * math.sin(a)) for a in th[::-1]]
    from shapely.geometry import Polygon
    paths = wall_centrelines(Polygon(outer + inner), 0.03)
    assert len(paths) == 1
    ls = LineString(paths[0])
    assert ls.length == pytest.approx(math.pi * R, rel=0.08)
    assert all(abs(math.hypot(x, y) - R) < 0.01 for x, y in paths[0][3:-3])


def test_thick_wall_concentric(wall_stl, profile_300):
    """v0.2 rule ([ASSUMED], docs/classify_rules.md): a 100 µm wall with a 30 µm droplet (2–4 droplets
    wide, elongated) → contour-parallel rings at inset d/2 + j·pitch chained into ONE polyline.

    v1.6 D3 (Mike 2026-11-10): the rings start half the printed LINE width in (L/2 + j·pitch, L = 55 µm), so the
    55 µm bead's edge is on the contour: 2 rings at 27.5 / 42.5 µm (was 3 at 15 / 30 / 45 µm, measured with a
    droplet-wide bead)."""
    m, _ = prepare_mesh(load_mesh(wall_stl))
    layers = slice_mesh(m, profile_300, n_layers=1)
    poly = layers[0].polygons[0]
    res = classify(layers, profile_300)
    assert res.columns == [] and len(res.paths) == 1
    p = res.paths[0]
    assert p.kind == "wall" and p.layer_name == "PATH" and not p.closed and all(b == 0 for b in p.bulges)
    lw = profile_300.line_width_mm                                     # v1.6 D3: the bead is one line
    line = LineString(p.vertices)
    assert poly.buffer(-lw / 2 + 1e-6).contains(line)                  # bead centres ≥ L/2 inside
    deposit = line.buffer(lw / 2)
    assert deposit.difference(poly).area < 1e-6 * poly.area             # beads stay inside the contour
    assert deposit.intersection(poly).area > 0.97 * poly.area           # and cover the wall
    ys = sorted({round(y, 4) for _, y in p.vertices})
    assert ys == pytest.approx([-0.0225, -0.0075, 0.0075, 0.0225], abs=1e-4)   # 2 rings, 15 µm apart (D3)
    assert res.counts["thick_wall"] == 1 and res.counts["thick_wall_paths"] == 1


def test_thick_wall_v01_option_and_wide_wall_fill(wall_stl, profile_300):
    """thick_walls="fill" restores v0.1 (outline + raster); a wall wider than 4 droplets is fill anyway."""
    m, _ = prepare_mesh(load_mesh(wall_stl))
    layers = slice_mesh(m, profile_300, n_layers=1)
    res = classify(layers, profile_300, thick_walls="fill")
    kinds = sorted(p.kind for p in res.paths)
    assert kinds == ["fill", "outline"]
    outline = next(p for p in res.paths if p.kind == "outline")
    assert outline.closed and len(outline.vertices) == 4 and outline.layer_name == "OUTLINE"
    fill = next(p for p in res.paths if p.kind == "fill")
    assert not fill.closed and len(fill.vertices) >= 6       # boustrophedon, several rows, ONE path


# --------------------------------------------------------------------------- #
# classify: fill (ring / spiral / raster with hole)
# --------------------------------------------------------------------------- #
def test_ring_outline_hole_and_spiral(ring_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(ring_stl))
    layers = slice_mesh(m, profile_300, n_layers=2)
    poly = layers[0].polygons[0]
    assert len(layers[0].polygons) == 1 and len(poly.interiors) == 1
    res = classify(layers, profile_300)
    assert res.columns == []
    per_layer = [p for p in res.paths if p.k == 0]
    outlines = [p for p in per_layer if p.kind == "outline"]
    fills = [p for p in per_layer if p.kind == "fill"]
    assert len(outlines) == 2 and all(o.closed for o in outlines)      # exterior + hole
    assert len(fills) == 1 and fills[0].id.endswith("spiral")
    verts = np.asarray(fills[0].vertices)
    r = np.hypot(verts[:, 0], verts[:, 1])
    assert r.max() < 0.5 and r.min() > 0.3                             # stays inside the annulus
    assert np.all(np.diff(r) < 0)                                      # spirals inward
    assert fills[0].bulges[0] == pytest.approx(math.tan(math.radians(3) / 4))
    assert len(res.paths) == 6


def test_square_ring_raster_respects_hole(square_ring_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(square_ring_stl))
    layers = slice_mesh(m, profile_300, n_layers=1)
    poly = layers[0].polygons[0]
    assert len(poly.interiors) == 1
    res = classify(layers, profile_300)
    fills = [p for p in res.paths if p.kind == "fill"]
    assert fills and not any(p.id.endswith("spiral") for p in fills)
    safe = poly.buffer(1e-6)
    hole = Point(0, 0)
    for p in fills:
        ls = LineString(p.vertices)
        assert safe.contains(ls) and ls.distance(hole) > 0.1
    assert len(fills) <= 4                                              # zones, not one per stripe


def test_raster_single_path_for_convex():
    from shapely.geometry import box
    stripes = raster_fill(box(0, 0, 0.5, 0.3), 0.015, 0.0, 0.03)
    assert len(stripes) == 1 and len(stripes[0]) > 20
    assert box(0, 0, 0.5, 0.3).contains(LineString(stripes[0]))


# --------------------------------------------------------------------------- #
# overhang
# --------------------------------------------------------------------------- #
def test_overhang_vertical_is_printable(cyl_vertical_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_vertical_stl))
    rep = mesh_overhang(m, 40.0, profile_300)
    assert rep.fraction_below == 0.0 and rep.verdict == "printable" and rep.printable
    assert rep.face_mask.shape == (len(m.faces),)
    assert rep.notes and "base" in rep.notes[0]


def test_overhang_tilted_cylinders(cyl_60deg_stl, cyl_30deg_stl, profile_300):
    m60, _ = prepare_mesh(load_mesh(cyl_60deg_stl))
    rep = mesh_overhang(m60, 40.0, profile_300)
    T = np.radians(30.0)
    axis = np.array([math.sin(T), 0.0, math.cos(T)])
    lateral = np.abs(m60.face_normals @ axis) < 1e-6
    assert np.nanmin(rep.per_face_angle_deg[lateral]) == pytest.approx(60.0, abs=1.0)
    assert not rep.face_mask[lateral].any()                 # the 60° underside passes crit 40°
    assert rep.face_mask[~lateral].any()                    # the 30°-inclined end cap does not
    m30, _ = prepare_mesh(load_mesh(cyl_30deg_stl))
    rep30 = mesh_overhang(m30, 40.0, profile_300)
    assert rep30.verdict == "fix needed" and rep30.fraction_below > 0.1
    assert rep30.worst_angle_deg == pytest.approx(30.0, abs=1.0)


def test_wide_wall_is_fill(profile_300):
    """200 µm wall (> 4 droplets) → outline + raster, as v0.1."""
    import trimesh
    m, _ = prepare_mesh(trimesh.creation.box(extents=[1.0, 0.2, 0.1]))
    res = classify(slice_mesh(m, profile_300, n_layers=1), profile_300)
    assert sorted(p.kind for p in res.paths) == ["fill", "outline"]


# --------------------------------------------------------------------------- #
# v0.2: fast engine == trimesh reference, absolute XY, stats
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["ring_stl", "square_ring_stl", "wall_stl", "cyl_30deg_stl", "multi_shell_stl",
                                  "fin_stl"])
def test_fast_engine_matches_trimesh(name, request, profile_300):
    m, _ = prepare_mesh(load_mesh(request.getfixturevalue(name)))
    a = slice_mesh(m, profile_300, n_layers=12, engine="trimesh")
    b = slice_mesh(m, profile_300, n_layers=12, engine="fast")
    for La, Lb in zip(a, b):
        assert La.dropped_subtrace == Lb.dropped_subtrace and len(La.polygons) == len(Lb.polygons)
        for pa, pb in zip(La.polygons, Lb.polygons):
            assert pa.symmetric_difference(pb).area <= 1e-12 * max(pa.area, 1e-12)


def test_slice_keeps_absolute_xy(cyl_vertical_stl, profile_300):
    m = load_mesh(cyl_vertical_stl)
    m.apply_translation([0.3, -0.2, 0.2])            # not centred: XY must stay absolute
    for eng in ("fast", "trimesh"):
        layers = slice_mesh(m, profile_300, n_layers=4, engine=eng)
        c = layers[2].polygons[0].centroid
        assert (c.x, c.y) == (pytest.approx(0.3, abs=1e-9), pytest.approx(-0.2, abs=1e-9))


def test_slice_stats_and_open_contours(cyl_vertical_stl, fin_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_vertical_stl))
    st: dict = {}
    layers = slice_mesh(m, profile_300, n_layers=10, stats=st)
    assert st["kept_area_mm2"] == pytest.approx(10 * layers[0].polygons[0].area)
    assert st["dropped_area_mm2"] == 0 and st["open_contours"] == 0
    f, _ = prepare_mesh(load_mesh(fin_stl))
    st = {}
    slice_mesh(f, profile_300, n_layers=3, stats=st)
    assert st["prefiltered"] == 3 and st["dropped_area_mm2"] == pytest.approx(3 * 1.0 * 0.02, rel=1e-6)
    m.update_faces(np.arange(len(m.faces)) > 3)       # punch an unrepairable hole in the side wall
    st = {}
    out = slice_mesh(m, profile_300, n_layers=4, stats=st)
    assert st["open_contours"] >= 1 and all(L.polygons == [] for L in out)


# --------------------------------------------------------------------------- #
# v0.2: ring walls, strut tilt correction (R1), pillar_max threshold
# --------------------------------------------------------------------------- #
def test_ring_wall_is_one_closed_path(profile_300):
    import trimesh
    m, _ = prepare_mesh(trimesh.creation.annulus(r_min=0.28, r_max=0.32, height=0.01, sections=128))
    res = classify(slice_mesh(m, profile_300, n_layers=3), profile_300)
    walls = [p for p in res.paths if p.kind == "wall"]
    assert len(walls) == 3 and all(p.closed for p in walls)
    r = np.hypot(*np.asarray(walls[0].vertices).T)
    assert r.min() > 0.299 and r.max() < 0.301                         # on the medial circle r = 0.3


def test_ring_wall_with_a_spur_is_still_one_closed_ring(profile_300):
    """A small bump on a ring wall leaves a residual medial-axis spur: still ONE closed ring (the cycle
    carries ≥ 90 % of the graph); a ring with a long radial spoke is a branched wall (path cover)."""
    from shapely.geometry import Point, box
    from ajslice.model import SliceLayer
    ring = Point(0, 0).buffer(0.32, quad_segs=64).difference(Point(0, 0).buffer(0.28, quad_segs=64))
    bumpy = ring.union(box(0.31, -0.02, 0.345, 0.02))          # 35 × 40 µm bump: survives spur pruning
    import importlib
    C = importlib.import_module("ajslice.slicer.classify")   # (the package re-exports the function)
    seen = []
    orig = C._simple_cycle
    try:                                                        # prove the spur branch is exercised
        C._simple_cycle = lambda H: (seen.append(orig(H)), seen[-1])[1]
        res = classify([SliceLayer(k=0, z_mm=0.001, polygons=[bumpy])], profile_300)
    finally:
        C._simple_cycle = orig
    assert seen and seen[0] is None                             # not a plain cycle: it has a spur
    walls = [p for p in res.paths if p.kind == "wall"]
    assert len(walls) == 1 and walls[0].closed
    spoke = ring.union(box(0.30, -0.02, 0.60, 0.02))
    res2 = classify([SliceLayer(k=0, z_mm=0.001, polygons=[spoke])], profile_300)
    assert len(res2.paths) >= 2 or not res2.paths[0].closed


def test_tilted_thin_strut_is_a_column_not_a_wall(synth, profile_300):
    """R1: a Ø40 µm strut at 20° slices into 117 × 40 µm ellipses (aspect 2.9 > 2.5): the v0.1 rule
    made it a wall; with tilt correction it is ONE column whose lean is the built 20°."""
    m, _ = prepare_mesh(load_mesh(synth("SYNTH_strut_tilt20_d40_h200")))
    layers = slice_mesh(m, profile_300)
    old = classify(layers, profile_300, tilt_correction=False)
    assert old.columns == [] and {p.kind for p in old.paths} == {"wall"}
    res = classify(layers, profile_300)
    assert len(res.columns) == 1 and res.paths == []
    c = res.columns[0]
    # v1.6 D1 (2026-11-10): Ø40 µm is under one line (55 µm) → ArcR = droplet/2, one line wide (was D/2 = 20 µm)
    assert len(c.centers) == len(layers) and c.radius_mm == pytest.approx(0.015, rel=0.02)
    assert float(np.median(c.lean_deg)) == pytest.approx(20.0, abs=1.0)
    assert res.strut_width_mm[c.id] == pytest.approx(0.04, rel=0.02)   # un-tilted width = the strut Ø


def test_leaning_plate_stays_a_wall(profile_300, make_synthetic):
    """A 60 µm plate leaning 45° perpendicular to its length is stretched ACROSS the drift: never a strut."""
    sec = np.array([[-0.042, -0.2], [0.042, -0.2], [0.042, 0.2], [-0.042, 0.2]])   # 60/sin45 = 85 µm wide
    m, _ = prepare_mesh(make_synthetic.oblique_prism(sec, 0.1, 1.0))
    res = classify(slice_mesh(m, profile_300), profile_300)
    assert res.columns == []


def test_pillar_max_from_profile_and_near_miss(profile_300):
    """Mike's as-printed pillars are Ø128 µm > the 120 µm default: sliced as fill and COUNTED, so the
    pipeline can say "raise --pillar-max"; with pillar_max_diam_um = 130 they are one column.

    v1.6 D1, Mike 2026-11-10 11:49 ("if the solid post was solid in the original stl then it should remain a solid
    filled pillar"): one Arc prints a post to size up to one line + 2 droplets (ArcR 3d/2: 115 µm at preset 300), so the
    Ø128 µm post is no near miss — a higher --pillar-max would not make it a column: with 130 µm it prints traced
    (outline + fill, solid, to size) instead of as a fill over the limit.  The near miss and the profile's limit are
    shown with a lower limit: Ø110 µm posts under a 100 µm limit are counted, and are one column (ArcR 42.5 µm) at
    112 µm."""
    import trimesh
    from dataclasses import replace
    m, _ = prepare_mesh(trimesh.creation.cylinder(radius=0.064, height=0.02, sections=64))
    layers = slice_mesh(m, profile_300)
    res = classify(layers, profile_300)
    assert res.columns == [] and res.counts["compact_over_pillar_max"] == 0 and len(layers) == 10
    assert res.counts["strut_traced"] == 0                     # over the pillar limit: a fill as before, not counted
    big = replace(profile_300, pillar_max_diam_um=130.0)
    res2 = classify(layers, big)
    assert res2.columns == [] and res2.counts["compact_over_pillar_max"] == 0 and res2.counts["strut_traced"] == 10
    m110, _ = prepare_mesh(trimesh.creation.cylinder(radius=0.055, height=0.02, sections=64))
    l110 = slice_mesh(m110, profile_300)
    low = replace(profile_300, pillar_max_diam_um=100.0)
    res3 = classify(l110, low)
    assert res3.columns == [] and res3.counts["compact_over_pillar_max"] == len(l110) == 10
    assert all(d == pytest.approx(0.1099, abs=5e-4) for _, d in res3.near_miss)
    res4 = classify(l110, replace(profile_300, pillar_max_diam_um=112.0))
    assert len(res4.columns) == 1 and res4.counts["compact_over_pillar_max"] == 0
    assert res4.strut_width_mm["P000"] == pytest.approx(0.1099, abs=5e-4)
    assert res4.columns[0].radius_mm == pytest.approx(0.0425, abs=5e-4)


def test_boundary_clearance_matches_shapely_distance():
    from shapely.geometry import Polygon
    from ajslice.slicer.classify import _boundary_clearance
    rng = np.random.default_rng(0)
    th = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    outer = np.column_stack([np.cos(th) * (1 + 0.2 * np.sin(5 * th)), np.sin(th) * (1 + 0.2 * np.sin(5 * th))])
    poly = Polygon(outer, [np.column_stack([0.3 * np.cos(th), 0.3 * np.sin(th)])[::-1]])
    pts = rng.uniform(-1.2, 1.2, size=(500, 2))
    import shapely
    ref = shapely.distance(poly.boundary, shapely.points(pts))
    assert np.allclose(_boundary_clearance(poly)(pts), ref, rtol=0, atol=1e-12)


def test_simplify_tolerance_respects_step_limit(profile_300):
    from ajslice.slicer.classify import simplify_tolerance_mm
    lim = profile_300.layer_height_mm / math.tan(math.radians(profile_300.critical_angle_deg))
    assert simplify_tolerance_mm(profile_300) == pytest.approx(lim / 4)    # 0.6 µm < droplet/4 = 7.5 µm


# --------------------------------------------------------------------------- #
# v0.2: overhang regions + lean report fields
# --------------------------------------------------------------------------- #
def test_overhang_regions_and_worst_face(synth, profile_300):
    m, _ = prepare_mesh(load_mesh(synth("SYNTH_cyl_tilt30_d60_h400")))
    rep = mesh_overhang(m, 40.0, profile_300)
    assert rep.n_regions == 1 and rep.regions[0]["id"] == "R0"
    assert rep.regions[0]["area_fraction"] == pytest.approx(rep.fraction_below)
    assert rep.worst_angle_deg == pytest.approx(30.0, abs=1.0)
    assert rep.worst_face is not None and rep.face_mask[rep.worst_face]
    assert rep.worst_region["id"] == "R0"
    lo, hi = m.bounds
    x, y = rep.regions[0]["xy_mm"]
    assert lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]
    ok, _ = prepare_mesh(load_mesh(synth("SYNTH_cyl_oblique60_d60_h400")))
    rep60 = mesh_overhang(ok, 40.0, profile_300)
    assert rep60.fraction_below == 0.0 and rep60.n_regions == 0 and rep60.worst_face is None


def test_lean_report_location_and_basis(cyl_30deg_stl, profile_300):
    m, _ = prepare_mesh(load_mesh(cyl_30deg_stl))
    layers = slice_mesh(m, profile_300)
    res = classify(layers, profile_300)
    rows = column_lean_report(res.columns, 40.0, profile_300.layer_height_mm, strut_width_mm=res.strut_width_mm,
                              profile=profile_300)                     # v1.6 D1: the drop model's printed width
    r = rows[0]
    c = res.columns[0]
    i = int(np.argmin(c.lean_deg))
    assert r["min_lean_k"] == c.centers[i + 1][0]
    assert r["min_lean_xy_um"] == (pytest.approx(c.centers[i + 1][1] * 1000, abs=0.01),
                                   pytest.approx(c.centers[i + 1][2] * 1000, abs=0.01))
    assert r["base_xy_um"][0] == pytest.approx(c.centers[0][1] * 1000, abs=0.01)
    assert "[ASSUMED]" in r["basis"] and "2 µm" in r["basis"]
    assert r["printed_width_um"] == pytest.approx(60.0, rel=0.01) and r["modelled_width_um"] > 30


def test_prune_spurs_two_leaf_component_does_not_raise():
    """v0.3 fix: a 2-node component lists both ends as leaves; removing one left the other with degree 0 and
    v0.2.1 raised StopIteration (seen at the min-printable scale of a real 162k-face test plate)."""
    import networkx as nx
    from ajslice.slicer.classify import _prune_spurs
    G = nx.Graph()
    G.add_edge((0.0, 0.0), (0.001, 0.0), weight=0.001)
    G.add_edge((1.0, 0.0), (1.0, 0.5), weight=0.5)
    G.add_edge((1.0, 0.5), (1.0, 1.0), weight=0.5)
    clear = {(0.0, 0.0): 0.0, (0.001, 0.0): 0.0, (1.0, 0.0): 1.0, (1.0, 0.5): 1.0, (1.0, 1.0): 1.0}
    _prune_spurs(G, clear, min_clear=0.1, max_len=1.0)
    assert G.number_of_edges() == 2 and (0.0, 0.0) not in G and G.degree((0.001, 0.0)) == 0
