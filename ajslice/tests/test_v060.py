"""v0.6 (+ his answers): size-to-fit (uniform + 'scale height separately') and
features thinner than one trace WIDENED to one trace, keeping the pattern, with the gap check.  SYNTHETIC geometry."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ajslice import pipeline
from ajslice.io.stl import prepare_mesh
from ajslice.model import ProcessProfile
from ajslice.sizing import MIN_LAYERS, FitBox, fit_box

from ._extrude import extrude


@pytest.fixture(scope="module")
def prof():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)


def lattice(bar_um: float, cell_um: float, n: int = 6, h_um: float = 20.0):
    """SYNTHETIC: a square grid of bars (bar_um wide) around n × n cells (cell_um)."""
    b, c = bar_um / 1000.0, cell_um / 1000.0
    pitch = b + c
    side = n * pitch + b
    g = unary_union([box(i * pitch, 0, i * pitch + b, side) for i in range(n + 1)]
                    + [box(0, i * pitch, side, i * pitch + b) for i in range(n + 1)])
    return extrude(g, h_um / 1000.0)


# --------------------------------------------------------------------------- size-to-fit
def test_fit_uniform_takes_the_tightest_limit():
    fr = fit_box((10.0, 20.0, 2.0), FitBox(max_width_um=1000, max_depth_um=1000), 2.0)
    assert fr.limited_by == "depth" and fr.scale == pytest.approx(0.05) and fr.z_scale is None
    assert fr.size_um == pytest.approx((500.0, 1000.0, 100.0))
    assert fr.n_layers == 50


def test_fit_height_only_is_the_old_target_height():
    fr = fit_box((10.0, 20.0, 2.0), FitBox(max_height_um=400), 2.0)
    assert fr.limited_by == "height" and fr.scale == pytest.approx(0.2) and fr.z_scale is None
    assert fr.size_um[2] == pytest.approx(400.0)


def test_fit_enlarges_a_small_model_and_says_so():
    fr = fit_box((0.1, 0.1, 0.1), FitBox(max_width_um=1000), 2.0)
    assert fr.scale == pytest.approx(10.0)
    assert any("enlarged" in n for n in fr.notes)


def test_fit_uniform_flat_part_keeps_its_proportions():
    """The coasters (729 × 747 × 4 mm) in a 5 mm box: uniform → 13 layers, kept (no layer floor).
    v1.3 (dated edit): no 50-layer minimum, so no note.  Was: n < 50 and a note naming the
    toggle."""
    fr = fit_box((729.4, 746.8, 4.003), FitBox(max_width_um=5000, max_depth_um=5000, max_height_um=200), 2.0)
    assert fr.z_scale is None and fr.n_layers == 13
    assert fr.size_um[1] == pytest.approx(5000.0)
    assert not any("Scale height separately" in n for n in fr.notes)


def test_fit_uniform_thinner_than_a_layer_points_to_the_toggle():
    """v1.3: the toggle is named only when the uniform fit is thinner than one layer."""
    fr = fit_box((729.4, 746.8, 0.2), FitBox(max_width_um=5000, max_depth_um=5000), 2.0)
    assert fr.n_layers < MIN_LAYERS == 1
    assert any("thinner than one layer" in n and "Scale height separately" in n for n in fr.notes)


def test_fit_separate_height_keeps_xy_and_sets_z_to_the_box():
    """v1.3 (dated edit): Z is exactly the box's Z — 200 µm, 100 layers.  Was: Z only a ceiling,
    raised to the 50-layer floor (100 µm)."""
    fr = fit_box((729.4, 746.8, 4.003), FitBox(max_width_um=5000, max_depth_um=5000, max_height_um=200), 2.0,
                 separate_height=True)
    assert fr.scale == pytest.approx(5.0 / 746.8)                      # X / Y: one factor, the depth limit
    assert fr.size_um[0] == pytest.approx(729.4 * fr.scale * 1000.0)
    assert fr.size_um[2] == pytest.approx(200.0) and fr.n_layers == 100
    assert fr.z_scale is not None and fr.z_scale > fr.scale
    assert any("height set to the box's 200 µm" in n for n in fr.notes)


def test_fit_separate_height_the_coasters_box():
    """The case (2026-11-06, 2026-11-07): 4 × 4 mm × 150 µm, height separate → 150 µm, 75 layers."""
    fr = fit_box((729.4, 746.8, 4.003), FitBox(max_width_um=4000, max_depth_um=4000, max_height_um=150), 2.0,
                 separate_height=True)
    assert fr.size_um[1] == pytest.approx(4000.0) and fr.size_um[2] == pytest.approx(150.0) and fr.n_layers == 75


def test_fit_separate_height_low_limit_is_kept():
    """v1.3 (dated edit): a 60 µm box gives 60 µm, 30 layers, with no floor.  Was: a note "fewer than the 50-layer
    minimum"."""
    fr = fit_box((729.4, 746.8, 4.003), FitBox(max_width_um=5000, max_height_um=60), 2.0, separate_height=True)
    assert fr.size_um[2] == pytest.approx(60.0) and fr.n_layers == 30
    assert not any("minimum" in n for n in fr.notes)


def test_fit_separate_height_no_height_limit_keeps_proportions():
    """v1.3: with no height limit Z keeps the X / Y factor (21.4 µm for the coasters at 4 mm)."""
    fr = fit_box((729.4, 746.8, 4.003), FitBox(max_width_um=4000, max_depth_um=4000), 2.0, separate_height=True)
    assert fr.z_scale is None and fr.size_um[2] == pytest.approx(4.003 * 4.0 / 746.8 * 1000.0)


def test_fit_separate_height_below_one_layer_is_raised_to_one():
    fr = fit_box((729.4, 746.8, 4.003), FitBox(max_width_um=4000, max_height_um=0.5), 2.0, separate_height=True)
    assert fr.n_layers == 1 and any("height raised to one layer" in n for n in fr.notes)


def test_fit_separate_height_shrinks_z_to_the_limit():
    fr = fit_box((10.0, 10.0, 10.0), FitBox(max_width_um=1000, max_height_um=200), 2.0, separate_height=True)
    assert fr.scale == pytest.approx(0.1) and fr.size_um[2] == pytest.approx(200.0)
    assert fr.z_scale == pytest.approx(0.02)


def test_fit_errors():
    with pytest.raises(ValueError, match="at least one limit"):
        fit_box((1, 1, 1), FitBox(), 2.0)
    with pytest.raises(ValueError, match="must be > 0"):
        fit_box((1, 1, 1), FitBox(max_width_um=-5), 2.0)


def test_prepare_mesh_z_scale_and_note():
    m = extrude(box(0, 0, 2.0, 1.0), 0.5)
    out, note = prepare_mesh(m, scale=0.1, z_scale=0.4)
    assert out.extents == pytest.approx((0.2, 0.1, 0.2))
    assert "in X/Y and x0.4 in Z (height scaled separately)" in note
    with pytest.raises(ValueError):
        prepare_mesh(m, target_height_mm=0.1, z_scale=0.4)


def test_pipeline_z_scale_layers_and_summary(prof):
    m = extrude(box(0, 0, 1.0, 1.0), 0.1)
    res = pipeline.slice_mesh_obj(m, prof, scale=0.5, z_scale=1.0)
    s = res.summary()
    assert s["layers"] == 50 and s["z_scale"] == 1.0
    lo, hi = res.mesh.bounds
    assert (hi - lo)[:2] == pytest.approx((0.5, 0.5)) and (hi - lo)[2] == pytest.approx(0.1)
    assert pipeline.layer_count(m, prof, scale=0.5, z_scale=1.0) == 50
    assert pipeline.estimate_slice(m, prof, scale=0.5, z_scale=1.0).n_layers == 50
    with pytest.raises(ValueError, match="separate Z scale"):
        pipeline.slice_mesh_obj(m, prof, target_height_mm=0.05, z_scale=1.0)


# --------------------------------------------------------------------------- widening + gaps
def test_drop_mode_is_v05(prof):
    """20 µm bars (< the 30 µm min trace): thin='drop' prints nothing — every layer DROPPED (v0.5 behaviour)."""
    res = pipeline.slice_mesh_obj(lattice(20, 150), prof, thin="drop")
    s = res.summary()
    assert s["paths"] == 0 and s["thin_features"] == "drop" and s["widened"] == {}
    assert sum(1 for f in res.plan.flags if f.code == "DROPPED" and f.severity.value == "fail") == s["layers"]


def test_widen_prints_each_bar_as_one_trace_and_keeps_open_gaps(prof):
    res = pipeline.slice_mesh_obj(lattice(20, 150), prof)              # default: widen
    s = res.summary()
    w = s["widened"]
    assert s["thin_features"] == "widen" and w["features"] == s["layers"] == 10
    assert 19.0 < w["min_width_um"] < 25.0
    assert s["paths"] > 0 and not [f for f in res.plan.flags if f.code == "DROPPED"]
    # 36 cells per layer, 150 → ~115 µm after the 55 µm traces: all open, no GAP flag
    assert w["gaps_checked"] == 36 * s["layers"] and w["gaps_closed"] == 0 and w["gaps_narrowed"] == 0
    assert not [f for f in res.plan.flags if f.code == "GAP"]
    assert sum(1 for f in res.plan.flags if f.code == "WIDENED" and f.severity.value == "info") == s["layers"]
    assert not [f for f in res.plan.flags if f.code == "SKELETON" and f.severity.value == "warn"]
    assert any("thin features:" in ln for ln in res.plan.extra_header)
    # the printed traces cover the bars: every bar centreline is inside the printed footprint
    lw = prof.line_width_mm
    beads = unary_union([__import__("ajslice.rules.constraints", fromlist=["_path_geom"])._path_geom(pf)
                         .buffer(lw / 2) for pf in res.plan.paths if pf.k == 0])
    design = unary_union(res.plan.layers[0].polygons)
    assert design.difference(beads).area < 0.02 * design.area


def test_widen_closes_tight_gaps_and_estimates_the_size_that_keeps_them(prof):
    """60 µm cells between 20 µm bars: 55 µm traces leave ~25 µm (< the 30 µm min trace) → closed.  Centreline pitch 80
    µm → (60 + 55) / 80 = ×1.4375 keeps them at the clearance (est.); at ×1.47 they stay open."""
    m = lattice(20, 60)
    res = pipeline.slice_mesh_obj(m, prof)
    w = res.summary()["widened"]
    assert w["gaps_closed"] == w["gaps_checked"] == 36 * 10
    assert w["keep_gaps_factor"] == pytest.approx(1.4375, rel=0.02)
    gaps = [f for f in res.plan.flags if f.code == "GAP"]
    # 2026-12-12 (1.9): the ten layers close the same gaps, so they are one run: one GAP warning on its first layer
    # naming layers 0–9, each other layer its own facts as an INFO (before: a warning on each of the ten layers)
    assert len(gaps) == 10 and [f.severity.value for f in gaps] == ["warn"] + ["info"] * 9
    assert "the pattern is not kept on layers 0–9" in gaps[0].message
    assert any(n.startswith("GAP:") and "keeps 95 % of it apart / open" in n for n in res.notes)
    w2 = pipeline.slice_mesh_obj(m, prof, scale=w["keep_gaps_factor"] * 1.02).summary()["widened"]
    assert w2["gaps_checked"] > 0 and w2["gaps_closed"] == 0 and w2["gaps_narrowed"] == 0


def test_one_trace_walls_narrowing_gaps_are_flagged_without_widening(prof):
    """At ×1.2 the bars are 24 µm but their crossings are wider than the min trace: nothing is widened, yet one 55 µm
    trace per bar leaves ~41 µm — below the 60 µm clearance: narrowed, flagged."""
    w = pipeline.slice_mesh_obj(lattice(20, 60), prof, scale=1.2).summary()["widened"]
    assert w["features"] == 0 and w["gaps_narrowed"] == w["gaps_checked"] > 0 and w["gaps_closed"] == 0


def test_printed_over_holes_count_as_closed_gaps(prof):
    """A plate with 20 µm holes (< the min trace): the slicer prints them over — the gap check counts them closed."""
    holes = [box(0.1 + 0.1 * i, 0.1 + 0.1 * j, 0.12 + 0.1 * i, 0.12 + 0.1 * j) for i in range(4) for j in range(4)]
    plate = box(0, 0, 0.52, 0.52).difference(unary_union(holes))
    res = pipeline.slice_mesh_obj(extrude(plate, 0.01), prof)
    w = res.summary()["widened"]
    assert w["gaps_printed_over"] == 16 * res.plan.n_layers and w["gaps_closed"] >= w["gaps_printed_over"]
    # small pores in a solid plate: below 5 % of the area → INFO, not WARN
    assert all(f.severity.value == "info" for f in res.plan.flags if f.code == "GAP")


def test_widen_and_drop_estimates_differ_only_by_the_thin_features(prof):
    m = lattice(20, 150)
    pd = pipeline.estimate_print_time(m, prof, thin="drop")
    pw = pipeline.estimate_print_time(m, prof, thin="widen")
    assert pd.length_mm == 0.0 and pw.length_mm > 0.0


def test_cli_fit_and_thin_flags(tmp_path, capsys):
    from ajslice.cli import main
    stl = tmp_path / "SYNTH_lattice.stl"
    lattice(20, 150).export(stl)
    out = tmp_path / "o"
    rc = main(["slice", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
               "--max-width", "2000", "--max-height", "40", "--separate-height", "--summary-json", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc in (0, 1), err[-1500:]
    assert "size-to-fit (≤ 40 µm tall, ≤ 2,000 µm wide)" in err
    import json
    s = json.loads((out / "SYNTH_lattice_summary.json").read_text(encoding="utf-8"))
    assert s["layers"] == 20 and s["z_scale"] is not None and s["thin_features"] == "widen"
    assert main(["slice", str(stl), "--max-width", "2000", "--height", "40", "--out", str(tmp_path / "x")]) == 2
    assert "not both" in capsys.readouterr().err
    assert main(["slice", str(stl), "--separate-height", "--out", str(tmp_path / "y")]) == 2
    assert "--separate-height goes with" in capsys.readouterr().err


def test_fin_is_widened_and_counted():
    """The blind b07 fin (20 µm thick, below the 30 µm min trace) beside a Ø60 µm pillar: v0.6 prints it as one trace
    per layer — counted (WIDENED), not dropped; the pillar is unchanged."""
    from .blind import _bt
    import trimesh
    fin = trimesh.creation.box(extents=[0.5, 0.02, 0.05])
    fin.apply_translation([0.3, 0.0, 0.025])
    res = _bt.run_pipeline(trimesh.util.concatenate([fin, _bt.tilted_cylinder(90, d_um=60, h_um=50)]))
    s = res.summary()
    assert s["layers"] == 25 and s["columns"] == 1 and s["paths"] == 25 and s["dropped_subtrace"] == 0
    assert s["widened"]["features"] == 25 and 19.0 < s["widened"]["min_width_um"] < 21.0
    assert sum(1 for f in res.plan.flags if f.code == "WIDENED") == 25
    assert any("25 contour(s) on 25 layer(s) are narrower than the 30 µm min trace" in n for n in s["notes"])


def test_tiny_pillar_becomes_a_point_drop():
    """A Ø10 µm cylinder (the blind b07 all-sub-trace model): v0.6 prints one point drop per layer."""
    from .blind import _bt
    res = _bt.run_pipeline(_bt.tilted_cylinder(90, d_um=10, h_um=40))
    s = res.summary()
    assert s["columns"] == 1 and s["predicted_features"] == s["layers"] == 20 and s["dropped_subtrace"] == 0


def test_dense_sub_trace_specks_merge_into_their_footprint(prof):
    """SYNTHETIC: a 12 × 12 field of Ø10 µm posts 15 µm apart (far below the min trace, closer than one droplet):
    point drops 30 µm wide would overlap — they print merged into one region, reported; the size that keeps them
    apart is (clearance + 2·droplet) / pitch (est.)."""
    from shapely.geometry import Point
    posts = unary_union([Point(i * 0.015, j * 0.015).buffer(0.005, 16) for i in range(12) for j in range(12)])
    res = pipeline.slice_mesh_obj(extrude(posts, 0.01), prof)
    w = res.summary()["widened"]
    n = res.plan.n_layers
    assert w["features"] == 144 * n and w["merged_features"] == 144 * n and w["merged_regions"] == n
    assert res.summary()["columns"] == 0 and res.summary()["paths"] > 0          # one region per layer, not 144 struts
    assert not [f for f in res.plan.flags if f.code == "CLEARANCE"]
    gaps = [f for f in res.plan.flags if f.code == "GAP"]
    assert len(gaps) == n and "print merged into 1 region(s)" in gaps[0].message
    # nearest post: edge gap 5 µm + Ø10 → pitch 15 µm; footprint 2 × (15 + 15) = 60 µm → (60 + 60) / 15 = ×8
    assert w["keep_gaps_factor"] == pytest.approx(8.0, rel=0.05)
