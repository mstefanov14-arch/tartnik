"""
v0.8.0 — core changes behind the desktop app:
* fill-edge placement (`edge` = auto | inset | contour; slicer.classify): "Fill outlines should be fit as you determine
  is best, or depending on the design (IE - a stylistic geometric design may go one way, and a functional high area
  fill for something like batteries would go another)";
* a shutter-time baseline in the presets (0.2 s per feature, from his approximate run times) counted in print times.
SYNTHETIC shapes only (extruded shapely polygons).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
from shapely.geometry import Point, Polygon, box

from ajslice.model import ProcessProfile
from ajslice.pipeline import slice_mesh_obj
from ajslice.tests._extrude import extrude

LW = 0.055          # the 300 preset's printed line width (mm)


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)


SHAPES = {
    "solid": Point(0, 0).buffer(0.5, quad_segs=32),                                       # a pad: isolated, no hole
    "holed": Point(0, 0).buffer(0.5, quad_segs=32).difference(Point(0, 0).buffer(0.1, quad_segs=32)),
    "pair": box(-0.44, -0.2, -0.04, 0.2).union(box(0.04, -0.2, 0.44, 0.2)),               # 80 µm gap
    "far": box(-1.4, -0.2, -0.6, 0.2).union(box(0.6, -0.2, 1.4, 0.2)),                    # 1.2 mm apart
}


def _slice(geom, profile, edge, h=0.01):
    return slice_mesh_obj(extrude(geom, h), profile, edge=edge, cal_box_mm=None, workers=1)


def _outer(plan, k=0):
    outl = [pf for pf in plan.paths if pf.kind == "outline" and pf.k == k]
    return max((Polygon(pf.vertices) for pf in outl), key=lambda q: q.area)


# v1.6 D2 (the outer boundary of any print is the outer edge of a line or a printed droplet):
# "auto" insets every body — the solid and the far pair too (were on the contour, False); "contour" is *Full coverage*
@pytest.mark.parametrize("name, auto_inset", [("solid", True), ("holed", True), ("pair", True), ("far", True)])
def test_auto_insets_patterns_and_keeps_solid_isolated_fills_on_the_contour(p300, name, auto_inset):
    g = SHAPES[name]
    res = {e: _slice(g, p300, e) for e in ("contour", "inset", "auto")}
    c = {e: r.classify_counts for e, r in res.items()}
    assert c["contour"]["edge_inset"] == 0 and c["contour"]["edge_contour"] > 0
    assert c["inset"]["edge_inset"] > 0 and c["inset"]["edge_contour"] == 0
    assert (c["auto"]["edge_inset"] > 0) is auto_inset
    # the inset outline sits half a line width inside: its area is the design polygon shrunk by L/2
    part = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
    a_in = _outer(res["inset"].plan).area
    assert a_in == pytest.approx(Polygon(part.exterior).buffer(-LW / 2).area, rel=0.02)
    assert _outer(res["contour"].plan).area == pytest.approx(Polygon(part.exterior).area, rel=0.02)
    # same number of paths: the inset moves the beads, it does not add or drop features
    assert len(res["inset"].plan.paths) == len(res["contour"].plan.paths)


def test_inset_keeps_a_hole_open_where_the_contour_narrows_it(p300):
    g = SHAPES["holed"]
    hole = {}
    for e in ("contour", "inset"):
        plan = _slice(g, p300, e).plan
        rings = [Polygon(pf.vertices) for pf in plan.paths if pf.kind == "outline" and pf.k == 0]
        inner = min(rings, key=lambda q: q.area)
        hole[e] = math.sqrt(inner.area / math.pi) * 2 * 1000.0 - LW * 1000.0   # printed opening (µm): ring Ø − L
    assert hole["inset"] == pytest.approx(200.0, abs=3.0)                     # the design hole, Ø 200 µm
    assert hole["contour"] == pytest.approx(200.0 - 55.0, abs=3.0)            # v0.7: L narrower


def test_a_neck_narrower_than_a_line_keeps_its_section_on_the_contour(p300):
    dumbbell = box(-0.5, -0.2, -0.1, 0.2).union(box(0.1, -0.2, 0.5, 0.2)).union(box(-0.1, -0.02, 0.1, 0.02))
    r = _slice(dumbbell, p300, "inset")
    # v1.5 (E1, 2026-11-09): only the part within one line of the 40 µm neck keeps its outline on the contour (the
    # section is not put back on the contour whole: "partial"); the neck still prints in full, the rest is inset
    assert r.classify_counts["edge_partial"] > 0 and r.classify_counts["edge_fallback"] == 0
    from ajslice.preview.coverage import layer_coverage
    cov = layer_coverage(r.plan, 0)
    assert cov.deposited.intersection(box(-0.1, -0.02, 0.1, 0.02)).area == pytest.approx(0.2 * 0.04, rel=1e-3)
    full = layer_coverage(_slice(dumbbell, p300, "contour").plan, 0)
    assert cov.spill.area < 0.25 * full.spill.area


def test_the_header_says_where_the_edges_went(p300):
    r = _slice(SHAPES["holed"], p300, "auto")
    line = next(h for h in r.plan.extra_header if h.startswith("fill edges"))
    # 2026-12-13 (1.9): the line no longer ends with a name and a date (that clause of the assertion is gone)
    assert "inset by half the 55 um line width" in line
    # v1.6 D2: a solid isolated section is inset in "auto" too, and the header says so (was: no line, on the contour)
    solid = next(h for h in _slice(SHAPES["solid"], p300, "auto").plan.extra_header if h.startswith("fill edges"))
    assert "inset by half the 55 um line width" in solid and ", 0 on the contour" in solid


def test_edge_is_validated_and_passed_by_the_app_helper(p300, tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        _slice(SHAPES["solid"], p300, "outside")
    from ajslice.ui import _helpers as H
    seen = {}

    def fake(path, profile, **kw):
        seen.update(kw)
        raise ValueError("stop")
    import ajslice.pipeline as P
    monkeypatch.setattr(P, "slice_stl", fake)
    H.run_pipeline(tmp_path / "x.stl", p300, target_height_mm=None, passes=1, cal_box_mm=None, edge="auto")
    assert "edge" not in seen                                    # the default is not passed (contract stubs)
    H.run_pipeline(tmp_path / "x.stl", p300, target_height_mm=None, passes=1, cal_box_mm=None, edge="inset")
    assert seen["edge"] == "inset"


def test_cli_edge_flag(tmp_path):
    import subprocess
    import sys
    stl = tmp_path / "SYNTH_holed.stl"
    extrude(SHAPES["holed"], 0.01).export(stl)
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, "-m", "ajslice.cli", "slice", str(stl), "--nozzle", "300", "--droplet", "30",
                        "--layer", "2", "--crit", "40", "--edge", "contour", "--out", str(out)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode in (0, 1), r.stderr
    assert "fill edges" not in (out / "SYNTH_holed.lsp").read_text()
    r = subprocess.run([sys.executable, "-m", "ajslice.cli", "slice", str(stl), "--nozzle", "300", "--droplet", "30",
                        "--layer", "2", "--crit", "40", "--out", str(tmp_path / "o2")],
                       capture_output=True, text=True, timeout=600)
    assert "fill edges (auto)" in (tmp_path / "o2" / "SYNTH_holed.lsp").read_text()


def test_presets_carry_the_shutter_baseline_and_times_count_it():
    from ajslice import calibration as C
    from ajslice.lisp.order import plan_travel
    from ajslice.pipeline import print_time_block
    for key in (300, "300-NMC", 150):
        p = ProcessProfile.from_nozzle(key)
        assert p.shutter_cycle_s == 0.2
        assert "shutter" in p.preset_notes["shutter_cycle_s"].lower()
        assert "[ASSUMED]" in p.preset_notes["shutter_cycle_s"]
    plan, _ = C.coupon(ProcessProfile.from_nozzle("300-NMC"))
    b = print_time_block(plan, plan_travel(plan))
    n = plan.predicted_features()
    assert b["shutter_seconds"] == pytest.approx(0.2 * n, rel=1e-6)
    assert b["total_seconds"] == pytest.approx(b["seconds"] + b["travel_seconds"] + 0.2 * n, abs=0.5)
    assert "shutter cycles" in b["total_text"] and "not timed" not in b["total_text"]


# --------------------------------------------------------------------------- #
# v0.8 fix round, core (the blind QA of the desktop app, docs/GUI_QA_REPORT.md)
# --------------------------------------------------------------------------- #
def test_a_generated_plan_counts_its_layers_in_the_summary():
    """The coupon's summary counted 0 layers while the app showed its FAIL layers."""
    from ajslice import calibration as C
    from ajslice.pipeline import SliceResult
    from ajslice.rules.constraints import run_all_checks
    from ajslice.ui import _helpers as H
    plan, _ = C.coupon(ProcessProfile.from_nozzle(300))
    run_all_checks(plan)
    r = SliceResult(plan=plan, mesh=None, scale_note=plan.scale_note)
    s = r.summary()
    fb = H.status_counts(H.statuses_from_flags(plan))
    assert sum(s["layer_status_counts"].values()) == plan.n_layers
    assert s["layer_status_counts"]["fail"] == fb["fail"] > 0
    assert len(s["failure_ranges"]) == len(H.ranges_from_statuses(H.statuses_from_flags(plan)))


def test_a_ring_spot_is_marked_where_the_text_says(p300):
    """A ring overhang's spot sat at its centroid — the empty centre — while the text named the rim."""
    import re
    from shapely.geometry import Point as P
    bowl = Point(0, 0).buffer(0.3, quad_segs=32).difference(Point(0, 0).buffer(0.25, quad_segs=32))
    wider = Point(0, 0).buffer(0.32, quad_segs=32).difference(Point(0, 0).buffer(0.25, quad_segs=32))
    import trimesh
    m = trimesh.util.concatenate([extrude(bowl, 0.002), extrude(wider, 0.002).apply_translation((0, 0, 0.002))])
    r = slice_mesh_obj(m, p300, cal_box_mm=None, workers=1)
    k = next(s.k for s in r.layer_status() if s.severity == "fail")
    ex = r.explain_layer(k)
    s0 = ex.spots[0]
    assert s0.polygon.buffer(1e-6).contains(P(s0.xy_mm))
    x, y = (float(v) for v in re.search(r"near \((-?\d+), (-?\d+)\) µm", ex.text).groups())
    assert (x, y) == pytest.approx((s0.xy_mm[0] * 1000, s0.xy_mm[1] * 1000), abs=1.0)
    from ajslice.preview.explain_view import spot_rows
    assert all(str(v) != "-0.0" for row in spot_rows(ex) for v in row.values())


def test_the_app_and_library_summary_is_the_clis(p300):
    """The app's summary.json lacked the CLI's route / CALIB_BOX / arc / band keys."""
    import io
    import json
    import zipfile
    from ajslice.generators import pillar_grid
    from ajslice.rules.constraints import run_all_checks
    from ajslice.ui import _helpers as H
    g = pillar_grid(p300, 20, 0.5, 2, col_angles_deg=[90.0, 70.0], name="Grid")
    run_all_checks(g)
    s, _ = H.plan_summary_for(g)
    whole = json.loads(H.build_exports(g, s).summary_json)
    assert {"lab_route", "cal_box_line", "calculations_note", "arc_r_mm_drawn", "arc_r_rule", "files"} <= set(whole)
    bb = H.build_bands(g, s, 2)
    sj = json.loads(zipfile.ZipFile(io.BytesIO(bb.zip_bytes)).read("Grid_summary.json"))
    assert {"bands", "band_checklist", "band_new_drawing", "run_sheet"} <= set(sj)
    assert H.cli_summary(g, s, estimate={"n_layers": 20})["estimate"] == {"n_layers": 20}
