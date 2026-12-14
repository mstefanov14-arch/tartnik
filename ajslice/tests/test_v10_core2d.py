"""
v1.0 core 2D (builder B2): preview.coverage, dense pads, wavy walls trimmed at the circle, coupon v1.0, and the 2D
redesign operators F1 contour_harmonics / F2 lattice_coarsen / F3 thicken_strokes.

Mike 2026-10-31: "Battery pads should end up a fully 2D Dense circle"; "Cut at the circle, like the trim function in
AutoCAD"; "Removing details should NOT be done, it should instead be redesigned to maintain the general appearance."
Only SYNTHETIC plans / fixtures (fixtures/optimizer/synthetic) are used here.
"""
from __future__ import annotations

import csv
import io
from collections import Counter
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from ajslice import calibration as CAL
from ajslice.generators import PAD_GROUP_PITCH_MM, auto_pad_pitch, pad_2d, trim_to_circle, wavy_wall
from ajslice.lisp import emit_lisp
from ajslice.lisp.order import layer_entities, plan_start
from ajslice.model import BuildPlan, Column, PathFeature, ProcessProfile, SliceLayer
from ajslice.optimize import registry
from ajslice.optimize.contracts import OPERATOR_NAMES, OpReport, SectionStack, check_operator
from ajslice.preview import coverage as COV

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def nmc():
    return ProcessProfile.from_nozzle("300-NMC")


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


def _line(k, a, b, pid, kind="fill"):
    return PathFeature(k=k, kind=kind, vertices=[a, b], bulges=[0.0, 0.0], id=pid)


# --------------------------------------------------------------------------- #
# coverage
# --------------------------------------------------------------------------- #
def test_bead_width_follows_the_width_table(p300, nmc):
    assert COV.bead_width_mm(p300, 1) == pytest.approx(0.055)            # no table: the line width at every height
    assert COV.bead_width_mm(p300, 50) == pytest.approx(0.055)
    assert COV.bead_width_mm(nmc, 1) == pytest.approx(0.0563)
    assert COV.bead_width_mm(nmc, 10) == pytest.approx(0.104)
    assert COV.bead_width_mm(nmc, 0) == pytest.approx(0.0563)            # n ≥ 1


def test_bulge_sampling_stays_within_two_microns():
    pts = COV.bulge_polyline([(-1.0, 0.0), (1.0, 0.0)], [1.0, 1.0], closed=True)
    r = np.hypot(pts[:, 0], pts[:, 1])
    assert np.allclose(r, 1.0) and np.allclose(pts[0], pts[-1])
    mid = (pts[1:] + pts[:-1]) / 2.0                                      # chord midpoints: the largest error
    assert (1.0 - np.hypot(mid[:, 0], mid[:, 1])).max() <= 0.002 + 1e-12


def test_a_single_bead_covers_its_design(p300):
    plan = BuildPlan(name="Bead", profile=p300, cal_box_mm=None)
    plan.paths.append(_line(0, (0.0, 0.0), (1.0, 0.0), "b", kind="wall"))
    w = p300.line_width_mm
    plan.design = {0: LineString([(0, 0), (1, 0)]).buffer(w / 2, cap_style="flat")}
    cov = COV.layer_coverage(plan, 0)
    assert cov.coverage == pytest.approx(1.0) and cov.gaps.is_empty and cov.largest_gap_um == 0.0
    assert cov.deposited.area == pytest.approx(1.0 * w + math.pi * (w / 2) ** 2, rel=0.01)   # round caps
    assert cov.spill.area == pytest.approx(math.pi * (w / 2) ** 2, rel=0.03)                  # the two caps
    assert cov.overlap.is_empty
    seq = COV.deposition_sequence(plan, 0)
    assert [s.kind for s in seq] == ["travel", "path"] and seq[1].width_mm == pytest.approx(w)
    assert seq[1].length_mm == pytest.approx(1.0)


def _raster_square(profile, pitch, side=1.0):
    """Lines across a square (ends on its edges), the first and last a half line inside; ≈ `pitch` apart."""
    plan = BuildPlan(name="Raster", profile=profile, cal_box_mm=None)
    w = profile.line_width_mm
    n = int(math.ceil((side - w) / pitch - 1e-9)) + 1
    step = (side - w) / (n - 1)
    for i in range(n):
        y = -side / 2 + w / 2 + i * step
        plan.paths.append(_line(0, (-side / 2, y), (side / 2, y), f"r{i}"))
    plan.design = {0: box(-side / 2, -side / 2, side / 2, side / 2)}
    return plan


def test_a_raster_with_a_known_pitch_leaves_a_known_gap(p300):
    w = p300.line_width_mm
    plan = _raster_square(p300, 0.100)
    cov = COV.layer_coverage(plan, 0)
    step = (1.0 - w) / (len(plan.paths) - 1)                                   # ≈ 95 µm apart
    assert cov.largest_gap_um == pytest.approx((step - w) * 1000, abs=1.0)    # the open band between two lines
    assert 0.5 < cov.coverage < 0.75
    assert COV.fill_gap_findings(plan) and not COV.is_dense(cov)
    dense = _raster_square(p300, 0.9 * w)
    cd = COV.layer_coverage(dense, 0)
    assert COV.is_dense(cd) and cd.largest_gap_um == 0.0 and not cd.overlap.is_empty
    assert COV.fill_gap_findings(dense) == []
    s = COV.coverage_summary(plan)
    assert s["fill_gap_layers"] == [0] and s["largest_gap_um"] == pytest.approx(cov.largest_gap_um, abs=0.2)
    assert "basis" in s


def test_sequence_follows_the_lsp_print_order(p300):
    """nearest order: the playback strokes are the emitter's entities, reversed paths included."""
    plan = BuildPlan(name="Order", profile=p300, cal_box_mm=None, order="nearest")
    plan.paths += [_line(0, (2.0, 0.0), (1.0, 0.0), "far"), _line(0, (0.2, 0.0), (0.8, 0.0), "near"),
                   _line(0, (0.0, 1.0), (0.0, 2.0), "up")]
    ents, _, _ = layer_entities(plan, 0, start=plan_start(plan))
    strokes = COV.deposition_sequence(plan, 0, include_travel=False)
    assert [s.feature_id for s in strokes] == [e.path.id for e in ents]
    for s, e in zip(strokes, ents):
        assert np.allclose(s.points[0], e.vertices[0]) and np.allclose(s.points[-1], e.vertices[-1])
    assert any(e.variant == "reversed" for e in ents)
    full = COV.deposition_sequence(plan, 0)
    assert [s.index for s in full] == list(range(len(full)))
    assert all(s.width_mm == 0 for s in full if s.kind == "travel")
    # the playback state: the first strokes only, growing to the whole layer
    g1 = COV.deposited_geometry(plan, 0, upto=2)
    gall = COV.deposited_geometry(plan, 0)
    assert 0 < g1.area < gall.area and COV.deposited_geometry(plan, 0, upto=len(full)).equals(gall)


def test_drops_repeats_and_passes_deposit_again(p300):
    plan = BuildPlan(name="Drops", profile=p300, cal_box_mm=None)
    plan.columns.append(Column(id="P", centers=[(0, 0.0, 0.0)], radius_mm=0.015, extra_drops={0: 1}))
    plan.columns.append(Column(id="Q", centers=[(0, 0.5, 0.0)], radius_mm=0.015, extra_drops={0: -1}))   # left out
    seq = COV.deposition_sequence(plan, 0, include_travel=False)
    # v1.5 (E2, 2026-11-09): a drop prints the slicer's own disc (`model.printed_arc_radius_mm`, the checks' size).
    # v1.6 (work-package, M1 — process rule, an R15 pillar prints 55 µm): one line wide at ArcR = droplet / 2, Ø 55 µm
    # (1.5: ArcR + droplet / 2, Ø 60 µm)
    assert [s.feature_id for s in seq] == ["P", "P"] and all(s.width_mm == pytest.approx(0.055) for s in seq)
    cov = COV.layer_coverage(plan, 0, design=Point(0, 0).buffer(0.015, quad_segs=16))
    assert cov.overlap.area == pytest.approx(math.pi * 0.0275 ** 2, rel=0.03)      # the second drop
    pad = pad_2d(0.4, 3, p300, rotate_deg=0)                                         # 3 copy passes (v1.1: unrotated)
    s3 = COV.deposition_sequence(pad, 0, include_travel=False)
    assert len(s3) == 3 * len(pad.paths)
    c3 = COV.layer_coverage(pad, 0)
    assert c3.overlap.area > 0.9 * c3.deposited.area                               # every pass lies on the last


def test_a_sliced_plan_widens_its_beads_with_the_layer_index(nmc):
    plan = BuildPlan(name="Sliced", profile=nmc, cal_box_mm=None)
    sq = box(0, 0, 0.5, 0.5)
    for k in range(12):
        plan.layers.append(SliceLayer(k=k, z_mm=(k + 0.5) * 0.00359, polygons=[sq]))
        plan.paths.append(PathFeature(k=k, kind="outline", vertices=[(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)],
                                      bulges=[0, 0, 0, 0], closed=True, id=f"o{k}"))
    w0 = COV.deposition_sequence(plan, 0, include_travel=False)[0].width_mm
    w9 = COV.deposition_sequence(plan, 9, include_travel=False)[0].width_mm
    assert w0 == pytest.approx(0.0563) and w9 == pytest.approx(0.104)
    cov = COV.layer_coverage(plan, 9)
    assert "design: slice section" in cov.notes and cov.design.equals(sq)
    assert cov.largest_gap_um > 200                                                  # an outline only: open middle


def test_coverage_is_fast_enough_for_the_playback(p300, monkeypatch):
    """A busy synthetic layer (300 short beads) in well under the 0.5 s budget per layer, then from the cache."""
    # T-c (process rule, design rule; changed 2026-11-14): "first < 2 s, again < 0.01 s" became the work done — the
    # deposit of the layer is built once, and the second call is served from the first one's cache (the same object);
    # the seconds are printed, not asserted
    built = []
    real_dep = COV.deposited_geometry
    monkeypatch.setattr(COV, "deposited_geometry", lambda plan, k, *a, **kw: built.append(k) or real_dep(plan, k, *a, **kw))
    plan = BuildPlan(name="Busy", profile=p300, cal_box_mm=None, order="nearest")
    rng = np.random.default_rng(7)
    for i in range(300):
        x, y = rng.uniform(0, 3, 2)
        plan.paths.append(_line(0, (x, y), (x + 0.2, y + 0.05), f"s{i}", kind="wall"))
    plan.design = {0: box(0, 0, 3.2, 3.1)}
    t0 = time.perf_counter()
    a = COV.layer_coverage(plan, 0)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = COV.layer_coverage(plan, 0)
    again = time.perf_counter() - t0
    print(f"layer coverage {first:.3f} s, again {again:.4f} s (reported, not asserted)")
    assert b is a and built == [0]


def test_coverage_png_draws_a_layer(p300, tmp_path):
    png = COV.coverage_png(_raster_square(p300, 0.1), 0)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 10_000


# --------------------------------------------------------------------------- #
# dense pads
# --------------------------------------------------------------------------- #
def test_pad_pitch_auto_is_dense_and_group_keeps_the_nmc_gaps(nmc):
    auto = pad_2d(1.0, 1, nmc, pitch="auto")
    cov = COV.layer_coverage(auto, 0)
    assert cov.coverage == pytest.approx(1.0, abs=1e-9) and COV.is_dense(cov)
    info = auto.pad_pitch_info
    assert info["overlap"] == pytest.approx(0.15) and info["pitch_mm"] == pytest.approx(0.0563 * 0.85)
    assert "auto pitch 47.9 um/rev" in auto.scale_note and auto.design[0].area == pytest.approx(math.pi * 0.25, rel=3e-3)
    group = pad_2d(1.0, 1, nmc, pitch="group")
    g = COV.layer_coverage(group, 0)
    assert 40.0 <= g.largest_gap_um <= 45.0                      # 100 µm per turn − a 56 µm line (findings #3)
    # parent measurement of the D4 image (ours), 2026-10-31: ~25 µm FWHM bands at 4 layers, D8 / D16 closed — a
    # loose bound only (one image; the model's log-linear width gives ~15 µm, see preview.coverage)
    g4 = COV.layer_coverage(pad_2d(0.4, 4, nmc, pitch="group", rotate_deg=0), 0)     # v1.1: stacked copies
    assert 5.0 <= g4.largest_gap_um <= 35.0
    assert COV.is_dense(COV.layer_coverage(pad_2d(0.4, 8, nmc, pitch="group", rotate_deg=0), 0))
    # the auto pitch at 8 layers uses the 8-layer bead (≈ 99 µm × 0.85)
    assert auto_pad_pitch(0.4, 8, nmc)["pitch_mm"] == pytest.approx(COV.bead_width_mm(nmc, 8) * 0.85)


def test_pad_python_default_is_still_the_group_reference(p300):
    ref = pad_2d(4, 8, p300)
    assert ref.paths[1].vertices == pad_2d(4, 8, p300, pitch="group").paths[1].vertices
    assert ref.scale_note == "pad 4 mm, spiral pitch 100 um/rev, 2399 vertices"
    assert pad_2d(4, 8, p300, pitch=0.05).paths[1].vertices == pad_2d(4, 8, p300, pitch_mm=0.05).paths[1].vertices
    with pytest.raises(ValueError):
        pad_2d(1, 1, p300, pitch="dense")


def test_a_measured_pad_pitch_in_the_preset_wins(nmc):
    import dataclasses
    prof = dataclasses.replace(nmc, pad_pitch_um=60.0)
    plan = pad_2d(1.0, 4, prof, pitch="auto")
    assert plan.pad_pitch_info["pitch_mm"] == pytest.approx(0.060) and plan.pad_pitch_info["overlap"] is None
    assert "preset pad_pitch_um" in plan.scale_note


# --------------------------------------------------------------------------- #
# wavy walls trimmed at the circle
# --------------------------------------------------------------------------- #
def _arc_centre(p0, p1, b):
    c = math.dist(p0, p1)
    h = c * (1 - b * b) / (4 * b)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    return ((p0[0] + p1[0]) / 2 - dy / c * h, (p0[1] + p1[1]) / 2 + dx / c * h)


def test_wavy_trim_keeps_every_arc_inside_the_circle(p300):
    R, L = 2.0, p300.line_width_mm
    Rt = R - L / 2
    plan = wavy_wall(4, 20, p300, trim=True)
    rows = [pf for pf in plan.paths if pf.kind == "wall"]
    partial = 0
    for pf in rows:
        pts = COV.bulge_polyline(pf.vertices, pf.bulges, False, tol_mm=0.0002)
        assert np.hypot(pts[:, 0], pts[:, 1]).max() <= Rt + 1e-6, pf.id
        for i in range(len(pf.vertices) - 1):
            b = pf.bulges[i]
            if abs(b) > 1e-12 and abs(abs(b) - 1.0) > 1e-9:            # a cut arc
                partial += 1
                p0, p1 = pf.vertices[i], pf.vertices[i + 1]
                assert min(abs(math.hypot(*p0) - Rt), abs(math.hypot(*p1) - Rt)) < 1e-9   # ends on the circle
                cx, cy = _arc_centre(p0, p1, b)                                          # same centre / radius
                assert math.isclose(math.dist((cx, cy), p0), 0.05, abs_tol=1e-9)
                assert math.isclose(math.dist((cx, cy), p1), 0.05, abs_tol=1e-9)
                rows_y = [-R + 0.0875 + j * 0.175 for j in range(int(2 * R / 0.175) + 1)]
                assert min(abs(cy - y) for y in rows_y) < 1e-9                    # the centre stays on its row
    assert partial >= 10
    untrimmed = wavy_wall(4, 20, p300)
    rmax = max(np.hypot(*COV.bulge_polyline(pf.vertices, pf.bulges, False).T).max()
               for pf in untrimmed.paths if pf.kind == "wall")
    assert rmax > R                                                       # finding #5: the v0.x bulges stick out
    assert "trimmed at the circle inset by half the 55 um bead at 20 pass(es)" in plan.scale_note
    assert COV.layer_coverage(plan, 0).spill.area < 1e-4 < COV.layer_coverage(untrimmed, 0).spill.area


def test_trim_cuts_arcs_like_autocad():
    # one up-semicircle from (-1, 0.9) to (-0.8, 0.9) (bulge −1: centre (-0.9, 0.9), r 0.1) crossing |p| = 1.3
    pieces = trim_to_circle([(-1.0, 0.9), (-0.8, 0.9)], [-1.0, 0.0], 1.3)
    assert len(pieces) == 1
    v, b = pieces[0]
    assert abs(b[0]) < 1.0 and math.isclose(math.hypot(*v[0]), 1.3, abs_tol=1e-9) and v[-1] == (-0.8, 0.9)
    assert math.isclose(math.dist(_arc_centre(v[0], v[1], b[0]), (-0.9, 0.9)), 0.0, abs_tol=1e-9)
    assert trim_to_circle([(5.0, 0.0), (6.0, 0.0)], [0.0, 0.0], 1.0) == []            # all outside


def test_wavy_reference_reproduction_is_unchanged(p300, tmp_path):
    a = emit_lisp(wavy_wall(4, 20, p300, outline=False), tmp_path / "a").text
    b = emit_lisp(wavy_wall(4, 20, p300, outline=False, trim=False), tmp_path / "b").text
    assert a == b and a.count('(cons 0 "LWPOLYLINE")') == 22 + 1                 # 22 rows + the CALIB_BOX
    assert "predicted features 440" in a
    assert 0 in wavy_wall(4, 1, p300).design and not wavy_wall(4, 1, p300).design[0].is_empty


# --------------------------------------------------------------------------- #
# coupon v1.0
# --------------------------------------------------------------------------- #
def test_coupon_has_the_pitch_row_auto_pads_and_designs(p300):
    plan, feats = CAL.coupon(p300)
    pitch = [f for f in feats if f.group == "pitch"]
    assert sorted((f.n, f.value) for f in pitch) == [(n, v) for n in (1, 4) for v in (40.0, 50.0, 60.0, 80.0, 100.0)]
    assert {f.id for f in pitch} == {f"Q{v}x{n}" for n in (1, 4) for v in (40, 50, 60, 80, 100)}
    assert sum(1 for p in plan.paths if p.id.startswith("Q40x4_k")) == 4
    assert all("(auto)" in f.design for f in feats if f.group == "pad")
    assert set(plan.pad_pitch_info) == {"D4", "D8", "D16"}
    assert set(plan.design) == set(range(plan.n_layers))
    rows = [r for r in CAL.sheet_rows(feats) if r["group"] == "pitch"]
    assert {r["measure"] for r in rows} == {"dense", "gap"} and len(rows) == 20
    old = CAL.coupon(p300, pad_pitch="group")[0]
    assert next(p for p in old.paths if p.id == "D4_k0").vertices[2:] != next(
        p for p in plan.paths if p.id == "D4_k0").vertices[2:]
    # the map labels the new row
    assert CAL.map_png(plan, feats)[:4] == b"\x89PNG"


def test_fit_reads_the_pitch_row_back_into_the_preset(p300, tmp_path):
    _, feats = CAL.coupon(p300)
    rows = CAL.sheet_rows(feats)
    for r in rows:
        if r["group"] == "pitch" and r["measure"] == "dense":
            v, n = float(r["feature_id"][1:].split("x")[0]), int(r["n_layers"])
            r["measured"] = "yes" if v <= (60 if n == 1 else 80) else "no"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CAL.SHEET_COLUMNS)
    w.writeheader()
    w.writerows(rows)
    res = CAL.fit(buf.getvalue())
    assert res.pad_pitch_by_layers == {1: 60.0, 4: 80.0} and res.pad_pitch_um == 60.0
    assert any(line.startswith("pad pitch that printed dense") for line in res.lines())
    table = CAL.preset_table(res, 300, preset_id="300-PITCH", when="2026-10-31")
    e = table["presets"]["300-PITCH"]
    assert e["pad_pitch_um"] == 60.0 and e["notes"]["pad_pitch_um"].startswith("measured 2026-10-31")
    assert e["calibration"]["pad_pitch_by_layers_um"] == {"1": 60.0, "4": 80.0}
    p = tmp_path / "t.json"
    p.write_text(json.dumps(table), encoding="utf-8")
    from ajslice.model import load_presets
    entry = load_presets(str(p))["300-PITCH"]
    prof = ProcessProfile(droplet_um=30, layer_height_um=2, line_width_um=entry["line_width_um"],
                          pad_pitch_um=entry["pad_pitch_um"])
    assert pad_2d(1.0, 1, prof, pitch="auto").pad_pitch_info["pitch_mm"] == pytest.approx(0.060)
    # an unmeasured row adds nothing (the v0.5.2 sheets fit as before)
    assert CAL.fit(CAL.sheet_rows(feats) + [{"group": "line", "measure": "width", "measured": "55",
                                             "feature_id": "L1", "n_layers": "1"}]).pad_pitch_um is None


# --------------------------------------------------------------------------- #
# operators: registry, F1, F2, F3
# --------------------------------------------------------------------------- #
def test_the_2d_operators_are_registered():
    st = registry.load_all()
    assert st["contour"] == "ok" and st["pattern"] == "ok"
    for name in ("contour_harmonics", "lattice_coarsen", "thicken_strokes"):
        assert name in OPERATOR_NAMES and check_operator(registry.get(name)) == []


def _stack_from_fixture(name, profile, *, height=None, width=None, planes=None):
    """A SectionStack of a SYNTHETIC fixture scaled to the envelope (B3's stack_from_mesh stand-in: same slice planes
    z = (k + ½) h, sections by slicer.section_polygons). `planes` = cut only these layers and repeat each over its
    band of identical layers (prisms)."""
    import trimesh
    from ajslice.slicer.slice import section_polygons
    m = trimesh.load_mesh(str(SYN / name), force="mesh")
    e = m.extents
    f = min(v for v in ((height / e[2]) if height else None, (width / max(e[0], e[1])) if width else None) if v)
    m.apply_scale(f)
    b = m.bounds
    m.apply_translation([-(b[0][0] + b[1][0]) / 2, -(b[0][1] + b[1][1]) / 2, -b[0][2]])
    h = profile.layer_height_mm
    n = int(math.floor(m.extents[2] / h + 1e-3))
    if planes is None:
        z = [(k + 0.5) * h for k in range(n)]
        secs = [shapely.union_all(p) if p else Polygon() for p, _ in section_polygons(m, z)]
    else:
        cut = {k: shapely.union_all(section_polygons(m, [(k + 0.5) * h])[0][0]) for k in planes}
        secs = [cut[max(kk for kk in planes if kk <= k)] for k in range(n)]
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h, name=name,
                        meta={"scale": f})


@pytest.fixture(scope="module")
def cup(lfp):
    return _stack_from_fixture("SYNTH_scalloped_cup.stl", lfp, height=0.5)


def test_f1_keeps_fewer_larger_scallops_on_the_cup(cup, lfp):
    from ajslice.optimize.contour import dominant_order, radial_profile
    new, rep = registry.get("contour_harmonics")(cup, lfp, intent="preserve")
    assert isinstance(rep, OpReport) and rep.op == "contour_harmonics"
    assert rep.elements_before["lobes"] == 24
    n_new = rep.elements_after["lobes"]
    assert 3 <= n_new < 24                                                # fewer, never a smooth circle
    p_min = rep.params["p_min_um"] / 1000.0
    L = COV.bead_width_mm(lfp, 1)
    assert p_min == pytest.approx(2 * L + lfp.clearance_at_mm(cup.n_layers))
    for k in (0, 100, cup.n_layers - 1):                                  # floor and wall layers
        sec = new.sections[k]
        assert sec.geom_type == "Polygon" and len(sec.interiors) == len(cup.sections[k].interiors)   # nothing deleted
        c = sec.centroid
        for j, ring in enumerate([sec.exterior] + list(sec.interiors)):
            r = radial_profile(np.asarray(ring.coords), (c.x, c.y))
            d = dominant_order(r, m_min=3)                                # the rebuilt order may be below 6
            assert d is not None and d["N"] == n_new                      # the rebuilt order, on every contour
            if j == 0:
                assert 2 * math.pi * float(np.mean(r)) / n_new >= p_min   # every lobe of the rim wider than p_min
        if sec.interiors:                                                  # walls ≥ one printed line
            assert Polygon(sec.interiors[0]).distance(Polygon(sec.exterior).exterior) >= 0.98 * L
    assert rep.added_mm3 > 0 and new is not cup and cup.sections[100].equals(cup.sections[100])
    vase, _ = registry.get("contour_harmonics")(cup, lfp, vase=True)
    assert len(vase.sections[0].interiors) == 1                            # vase mode: a one-bead outline


@pytest.fixture(scope="module")
def hexdisc(lfp):
    # a prism: every layer is the same section (one plane cut, repeated over the 200 layers of the 0.4 mm disc)
    return _stack_from_fixture("SYNTH_hex_lattice_disc.stl", lfp, width=8.0, planes=[0])


def test_f2_offers_both_lattice_variants_on_the_hex_disc(hexdisc, lfp):
    from ajslice.optimize.pattern import detect_pattern, holes_of
    L = COV.bead_width_mm(lfp, 1)
    clr = lfp.clearance_at_mm(hexdisc.n_layers)
    sec0 = hexdisc.sections[0]
    det = detect_pattern(sec0, L)
    assert det["kind"] == "hex" and det["symmetry"] == 6 and det["s0"] < L    # 20 µm struts: unprintable
    out = {}
    for var in ("utilization", "fine"):
        new, rep = registry.get("lattice_coarsen")(hexdisc, lfp, variant=var)
        sec = new.sections[0]
        assert Polygon(sec.exterior).symmetric_difference(Polygon(sec0.exterior)).area < 1e-9   # outline kept
        holes = [h["poly"] for h in holes_of(sec)]
        assert holes, var
        tree = shapely.STRtree(holes)
        st = min(h.distance(holes[int(tree.query_nearest(h, exclusive=True)[0])]) for h in holes)
        width = min(2 * shapely.maximum_inscribed_circle(h, 1e-4).length for h in holes)
        target = (2.0 if var == "utilization" else 1.25) * L                     # fine: 1.25 L (fix round 2)
        assert st >= target - 2e-3, (var, st)                                 # every strut ≥ its target
        assert width >= clr - 1e-3, (var, width)                              # holes open (≥ clearance)
        assert min(Polygon(sec.exterior).exterior.distance(h) for h in holes) >= L - 1e-6   # border band
        assert rep.elements_after["symmetry"] == 6 and rep.params["variant"] == var
        out[var] = (len(holes), rep.elements_after["cell_um"], new)
    assert out["utilization"][0] < out["fine"][0]                              # fewer cells …
    assert out["utilization"][1] > out["fine"][1]                              # … and larger ones
    assert out["utilization"][0] >= 19                                         # ≥ 2 rings still read as the pattern
    sd, _ = registry.get("lattice_coarsen")(hexdisc, lfp, intent="solid")      # intent picks the variant
    assert len(holes_of(sd.sections[0])) == out["utilization"][0]


def test_f3_redraws_thin_strokes_and_never_deletes(lfp):
    from ajslice.optimize.pattern import thin_skeleton
    sec = shapely.union_all([
        Point(0, 0).buffer(0.3),
        LineString([(0.3, 0), (1.2, 0)]).buffer(0.010, cap_style="flat"),                 # 20 µm stroke off a pad
        LineString([(-1.0, 0.6), (-0.7, 0.9), (-0.4, 0.6)]).buffer(0.0125, cap_style="flat"),
        LineString([(0.2, 0.8), (1.2, 0.8)]).buffer(0.010, cap_style="flat"),             # two strokes 60 µm apart
        LineString([(0.2, 0.86), (1.2, 0.86)]).buffer(0.010, cap_style="flat"),
    ])
    st = SectionStack(sections=[sec] * 5, z_mm=[(k + 0.5) * 0.002 for k in range(5)], layer_height_mm=0.002)
    new, rep = registry.get("thicken_strokes")(st, lfp)
    out = new.sections[0]
    L = COV.bead_width_mm(lfp, 1)
    assert out.buffer(1e-7).contains(sec) and rep.removed_mm3 <= 1e-12         # material only added
    assert out.contains(LineString([(0.4, 0), (1.1, 0)]).buffer(0.45 * L))     # the stroke is a full bead now
    assert out.contains(LineString([(-0.9, 0.7), (-0.75, 0.85)]).buffer(0.45 * L))
    assert out.contains(Point(0.7, 0.83))                                      # the close pair merged into one
    assert len(thin_skeleton(out, 0.8 * L)[0]) == 0                            # nothing much thinner than a bead (raster)
    assert "thin stroke" in rep.summary and rep.elements_after["thin_strokes"] == 0
    plain, r2 = registry.get("thicken_strokes")(SectionStack(sections=[box(0, 0, 1, 1)], z_mm=[0.001],
                                                             layer_height_mm=0.002), lfp)
    assert plain.sections[0].equals(box(0, 0, 1, 1)) and "nothing to change" in r2.summary


# --------------------------------------------------------------------------- #
# CLI (B2 block)
# --------------------------------------------------------------------------- #
TYPED = ["--droplet", "30", "--layer", "2", "--crit", "40"]


def test_cli_pad_pitch_wavy_trim_and_coverage(tmp_path, monkeypatch, capsys):
    import trimesh
    from ajslice.cli import main
    from ajslice.lisp.emit import header_predicted_features
    monkeypatch.chdir(tmp_path)
    assert main(["gen", "pad", "--dia", "1", "--passes", "2", "--out", "pa", *TYPED]) == 0
    assert "pad: auto pitch 46.8 um/rev" in capsys.readouterr().out
    assert main(["gen", "pad", "--dia", "1", "--passes", "2", "--pitch", "group", "--out", "pg", *TYPED]) == 0
    tg = (tmp_path / "pg" / "Pad_2D_1mm_x2.lsp").read_text()
    assert "spiral pitch 100 um/rev" in tg and "(group style)" in tg
    assert main(["gen", "pad", "--dia", "1", "--pitch", "0", "--out", "p0", *TYPED]) == 2
    assert main(["gen", "wavy", "--dia", "4", "--passes", "2", "--out", "wt", *TYPED]) == 0
    assert main(["gen", "wavy", "--dia", "4", "--passes", "2", "--no-trim", "--out", "wn", *TYPED]) == 0
    tw = (tmp_path / "wt" / "WavyWall_4mm_x2.lsp").read_text()
    assert "trimmed at the circle" in tw and header_predicted_features(tw) == 29 * 2   # 4 stubs kept (QA p8)
    assert "4 of them shorter than one line width (kept, like AutoCAD's trim" in tw
    assert header_predicted_features((tmp_path / "wn" / "WavyWall_4mm_x2.lsp").read_text()) == 23 * 2
    trimesh.creation.box(extents=[1.0, 1.0, 0.012]).export(str(tmp_path / "SYNTH_box.stl"))
    capsys.readouterr()
    assert main(["coverage", "SYNTH_box.stl", "--json", "--png", "cov.png", *TYPED]) == 0
    out = capsys.readouterr().out
    assert "coverage:" in out and "FILL_GAP" in out and (tmp_path / "cov.png").read_bytes()[:4] == b"\x89PNG"
    js = json.loads(out[out.index("{"):out.rindex("}") + 1])
    # v1.6 D2 (2026-11-10): "auto" prints the box inside its outline — its corners are not sprayed, so it is not dense;
    # *Full coverage* (--edge contour) is (was: dense in "auto" by the flat-pad rule)
    assert js["coverage"]["filled_layers"] == 6 and js["coverage"]["dense"] is False
    assert main(["coverage", "SYNTH_box.stl", "--json", "--edge", "contour", *TYPED]) == 0
    out = capsys.readouterr().out
    js = json.loads(out[out.index("{"):out.rindex("}") + 1])
    assert js["coverage"]["filled_layers"] == 6 and js["coverage"]["dense"] is True


# --------------------------------------------------------------------------- #
# fix round (parent 2026-10-31): no false scallops, openings never lost, ops provenance, bodies one by one
# --------------------------------------------------------------------------- #
def _prism(sec, n=12):
    return SectionStack(sections=[sec] * n, z_mm=[(k + 0.5) * 0.002 for k in range(n)], layer_height_mm=0.002)


def test_f1_leaves_plain_outlines_alone(lfp):
    """A square, a rounded square, a hexagon, a 6-point star, a rough oval: no scallop family → the same stack."""
    rough_th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    rng = np.random.default_rng(3)
    rough = Polygon(np.c_[(0.4 + 0.004 * rng.standard_normal(720)) * np.cos(rough_th),
                          (0.25 + 0.004 * rng.standard_normal(720)) * np.sin(rough_th)])
    shapes = {
        "square": box(-0.3, -0.3, 0.3, 0.3),
        "rounded square": box(-0.3, -0.3, 0.3, 0.3).buffer(-0.08).buffer(0.08, quad_segs=16),
        "hexagon": Polygon([(0.3 * math.cos(math.radians(60 * i)), 0.3 * math.sin(math.radians(60 * i)))
                            for i in range(6)]),
        "star": Polygon([((0.3 if i % 2 == 0 else 0.17) * math.cos(math.radians(30 * i)),
                          (0.3 if i % 2 == 0 else 0.17) * math.sin(math.radians(30 * i))) for i in range(12)]),
        "rough oval": rough.buffer(0),
        "square frame": box(-0.4, -0.4, 0.4, 0.4).difference(box(-0.25, -0.25, 0.25, 0.25)),
    }
    for name, sec in shapes.items():
        st = _prism(sec)
        new, rep = registry.get("contour_harmonics")(st, lfp)
        assert new is st, name                                            # unchanged: the very same stack
        assert "nothing to change" in rep.summary or "kept as they are" in rep.summary, (name, rep.summary)
        assert "0 µm wide" not in rep.summary and rep.added_mm3 == 0.0


def test_f1_still_finds_real_scallops_on_a_small_rim(lfp):
    th = np.linspace(0, 2 * np.pi, 960, endpoint=False)
    r = 0.25 + 0.03 * np.cos(16 * th)                                     # 16 scallops, 98 µm apart: too fine
    outer = Polygon(np.c_[r * np.cos(th), r * np.sin(th)])
    new, rep = registry.get("contour_harmonics")(_prism(outer.difference(outer.buffer(-0.02)), 60), lfp)
    assert rep.elements_before["lobes"] == 16 and 3 <= rep.elements_after["lobes"] < 16
    assert new.meta["ops"][-1]["op"] == "contour_harmonics" and new.meta["ops"][-1]["params"]["N"] == 16


def _art_section():
    """A free-form plate with irregular openings of many sizes, some narrower than the clearance and some separated
    by struts thinner than one bead — no repeat."""
    plate = box(0, 0, 2.0, 1.2)
    holes = [Point(0.3, 0.3).buffer(0.12), box(0.6, 0.15, 0.64, 0.9),                 # a 40 µm slot
             Polygon([(0.9, 0.2), (1.4, 0.25), (1.1, 0.6)]), box(0.665, 0.15, 0.7, 0.9),   # a 25 µm strut between slots
             Point(1.7, 0.9).buffer(0.05), box(1.5, 0.4, 1.9, 0.43), Point(0.25, 0.95).buffer(0.03)]
    return plate.difference(shapely.union_all(holes))


def test_f2_free_form_never_loses_an_opening(lfp):
    from ajslice.optimize.pattern import detect_pattern, holes_of
    sec = _art_section()
    n0 = len(holes_of(sec))
    assert detect_pattern(sec, COV.bead_width_mm(lfp, 1))["kind"] == "art" and n0 == 7
    for var in ("utilization", "fine"):
        new, rep = registry.get("lattice_coarsen")(_prism(sec), lfp, variant=var)
        out = new.sections[0]
        assert len(holes_of(out)) >= n0, var                               # every opening is still there
        for h in holes_of(sec):                                            # … at its place
            assert not out.contains(h["poly"].representative_point()), var
        assert Polygon(out.exterior).symmetric_difference(Polygon(sec.exterior)).area < 1e-9
        assert f"{n0} → " in rep.summary and f"→ 0 " not in rep.summary
        op = new.meta["ops"][-1]
        assert op["op"] == "lattice_coarsen" and op["params"]["variant"] == var
    # F3's merging joins strokes, never an opening of the design
    t3, r3 = registry.get("thicken_strokes")(_prism(sec), lfp)
    assert len(holes_of(t3.sections[0])) >= n0 and t3.meta["ops"][-1]["op"] == "thicken_strokes"


def test_f2_works_body_by_body_and_keeps_stripes(lfp):
    """Two small striped coasters in one section (the 9-coaster file at its real size): each keeps visible stripes,
    fewer and thicker for utilization."""
    from ajslice.optimize.pattern import holes_of

    def striped(cx):
        body = box(cx - 0.6, -0.6, cx + 0.6, 0.6)
        slots = [box(cx - 0.5, -0.5 + i * 0.09, cx + 0.5, -0.5 + i * 0.09 + 0.03) for i in range(12)]
        return body.difference(shapely.union_all(slots))
    sec = shapely.union_all([striped(-1.0), striped(1.0)])
    counts = {}
    for var in ("utilization", "fine"):
        new, rep = registry.get("lattice_coarsen")(_prism(sec, 20), lfp, variant=var)
        out = new.sections[0]
        per = [len(holes_of(out.intersection(box(cx - 0.7, -0.7, cx + 0.7, 0.7)))) for cx in (-1.0, 1.0)]
        assert all(n >= 1 for n in per), (var, per)                        # stripes visible in every body
        assert len(rep.params["bodies"]) == 2
        counts[var] = sum(per)
    assert counts["utilization"] <= counts["fine"]


def test_coverage_summary_is_quick_on_a_repeated_lattice_layer_stack(p300):
    """Many identical layers of a busy pattern: identical layers are worked once and sampled sparsely."""
    plan = BuildPlan(name="Lat", profile=p300, cal_box_mm=None, order="nearest")
    rings = [Point(0.25 * i, 0.25 * j).buffer(0.08) for i in range(10) for j in range(10)]
    for k in range(120):
        for n, r in enumerate(rings):
            xy = list(r.exterior.coords)[:-1:4]
            plan.paths.append(PathFeature(k=k, kind="outline", vertices=xy, bulges=[0.0] * len(xy), closed=True,
                                          id=f"r{n}_k{k}"))
        plan.design[k] = shapely.union_all([r.buffer(0.03).difference(r.buffer(-0.03)) for r in rings])
    # T-c (process rule, design rule; changed 2026-11-14): "< 2 s" became the work done — at most 12 of the 120
    # identical layers are checked (`layers_checked`, the count the summary gives); the seconds are printed, not
    # asserted
    t0 = time.perf_counter()
    s = COV.coverage_summary(plan)
    print(f"coverage summary {time.perf_counter() - t0:.2f} s (reported, not asserted)")
    assert s["layers_checked"] <= 12 and s["filled_layers"] == 120


def test_choose_order_keeps_the_rims_symmetry():
    """Fix round 2: never fewer than 6 scallops, 2 per side of the base's symmetry, a multiple of it; a divisor of N
    when one fits (the original spacing)."""
    from ajslice.optimize.contour import choose_count, choose_order
    assert choose_order(24, 6.4, 1.0) == (6, True)          # the largest divisor of 24 that fits
    assert choose_order(24, 12.0, 1.0) == (12, True)
    assert choose_order(24, 11.0, 1.0) == (8, True)          # 11, 10, 9 fit but do not divide 24
    assert choose_order(7, 6.5, 1.0) == (6, True)            # a prime order: the largest count that fits
    assert choose_order(24, 5.67, 1.0) == (6, False)         # fewer than 6 would print, but 6 is the floor
    assert choose_count(90, 6.0, 0.15, 4) == (40, True)      # a square: a multiple of 4 (no multiple of 4 divides 90)
    assert choose_count(90, 6.0, 0.15, 6) == (30, True)      # a hexagon: 36 fits, 30 divides 90
    assert choose_count(90, 1.5, 0.15, 6) == (12, False)     # 2 per side of a hexagon: 12 at least
    assert choose_count(90, 1.0, 0.15, 4) == (8, False)


def test_f1_cup_lobes_are_even_same_shape_bigger_and_keep_the_runs(lfp):
    """Parent fix rounds 1 and 3: the scalloped cup at 0.5 mm (B3's stack_from_mesh) → N′ divides 24, identical lobes
    evenly spaced, the same shape only bigger but within the part's size (depth = min(depth / period × new period,
    original crest + 1 line), ≥ one line; valleys on the mean outline, crests outward: material added and reported),
    the cavity kept, and the stack keeps its runs of identical layers (the plan merges them: no 250 distinct layers)."""
    import trimesh
    from ajslice.optimize.contour import radial_profile
    from ajslice.optimize.stack import layer_runs, stack_from_mesh
    st = stack_from_mesh(trimesh.load_mesh(str(SYN / "SYNTH_scalloped_cup.stl"), force="mesh"), lfp,
                         target_height_mm=0.5, max_width_mm=8.0)
    new, rep = registry.get("contour_harmonics")(st, lfp)
    n_new = rep.elements_after["lobes"]
    assert 24 % n_new == 0 and 3 <= n_new < 24
    assert len(layer_runs(new)) <= 2 * len(layer_runs(st))
    k = st.n_layers - 1
    old, sec = st.sections[k], new.sections[k]
    c = sec.centroid
    r = radial_profile(np.asarray(sec.exterior.coords), (c.x, c.y), 720)
    shift = 720 // n_new
    assert np.abs(r - np.roll(r, shift)).max() < 0.001                     # identical lobes, evenly spaced (≤ 1 µm)
    co = old.centroid
    r0 = radial_profile(np.asarray(old.exterior.coords), (co.x, co.y), 720)
    L = COV.bead_width_mm(lfp, 1)
    rbar = float(np.mean(r0))
    assert abs(r.min() - rbar) < 0.003                                       # valleys on the mean outline
    assert r.max() <= r0.max() + L + 0.002                                   # crests ≤ 1 line past the original's
    asp0 = (r0.max() - r0.min()) * 24 / (2 * math.pi * rbar)
    want = max(min(asp0 * 2 * math.pi * rbar / n_new, r0.max() - rbar + L), L)   # the shape, capped, ≥ 1 line
    assert r.max() - r.min() >= L and abs((r.max() - r.min()) / want - 1) < 0.2, (r.max() - r.min(), want)
    cav0, cav1 = Polygon(old.interiors[0]).area, Polygon(sec.interiors[0]).area
    assert cav1 >= 0.5 * cav0                                                 # the cavity is kept
    assert Polygon(sec.interiors[0]).distance(Polygon(sec.exterior).exterior) >= 0.98 * L   # wall ≥ one line
    v0 = sum(s.area for s in st.sections) * st.layer_height_mm
    ratio = (v0 + rep.added_mm3 - rep.removed_mm3) / v0                      # material added — and reported
    assert rep.params["volume_ratio"] == pytest.approx(ratio, rel=1e-3) and f"{ratio:.2f}× the original" in rep.summary
    assert rep.params["depth_um"] >= L * 1000 and 1.0 < ratio < 2.5 and rep.params["depth_set_by"] == "cap"
    for var in ("utilization", "fine"):                                     # no lattice here: F2 changes nothing
        same, r2 = registry.get("lattice_coarsen")(st, lfp, variant=var)
        assert same is st and "nothing to change" in r2.summary



# --------------------------------------------------------------------------- #
# fix round 2 (parent 2026-10-31): scallops along the arc length, gated on the original; too fine → DETAIL
# --------------------------------------------------------------------------- #
def _scalloped(base, n, depth_frac=0.03, per=24):
    """`n` scallops evenly spaced along the length of `base`, offset along its outward normal, peak-to-valley
    `depth_frac` × the base's equivalent radius (perimeter / 2π) — a SYNTHETIC trash-bin rim."""
    from shapely.geometry.polygon import orient
    ring = orient(base, 1.0).exterior
    P = ring.length
    s = np.arange(n * per) * (P / (n * per))
    pts = np.array([ring.interpolate(v).coords[0] for v in s])
    t = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]                                         # outward for a CCW ring
    amp = 0.5 * depth_frac * P / (2 * math.pi)
    return Polygon(pts + nrm * (amp * np.cos(2 * math.pi * n * s / P))[:, None]).buffer(0)


def _rounded_square(a):
    return box(-a, -a, a, a).buffer(-0.25 * a).buffer(0.25 * a, quad_segs=32)


def _rounded_ngon(n, r, rc):
    ng = Polygon([(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)])
    return ng.buffer(-rc).buffer(rc, quad_segs=16)


def test_f1_finds_scallops_on_squares_hexagons_and_rectangles(lfp):
    """Arc-length detection: a scalloped square / hexagon / rectangle counts (r(θ) about the centroid missed them);
    a rounded polygon without scallops does not (its 4 / 6 / 8 corners are its shape, not scallops)."""
    from ajslice.optimize.contour import arc_scallops, base_symmetry, straight_edged
    for name, base, sym in (("rounded square", _rounded_square(1.0), 4), ("hexagon", _rounded_ngon(6, 1.0, 0.0), 6),
                            ("rounded hexagon", _rounded_ngon(6, 1.0, 0.2), 6),
                            ("rounded rectangle", box(-1.5, -0.6, 1.5, 0.6).buffer(-0.15).buffer(0.15, quad_segs=32), 2)):
        for n in (24, 60, 90):
            sec = _scalloped(base, n, 0.012)
            arc = arc_scallops(sec.exterior)
            assert arc is not None and arc["N"] == n, (name, n)
            assert base_symmetry(arc["base"]) == sym and not straight_edged(sec.exterior, arc["depth"], n), (name, n)
    for name, plain in (("rounded hexagon", _rounded_ngon(6, 0.3, 0.06)), ("small-radius hexagon", _rounded_ngon(6, 0.3, 0.02)),
                        ("rounded octagon", _rounded_ngon(8, 0.3, 0.05)), ("rounded dodecagon", _rounded_ngon(12, 0.3, 0.03))):
        st = _prism(plain)
        new, rep = registry.get("contour_harmonics")(st, lfp)
        assert new is st and "nothing to change" in rep.summary, (name, rep.summary)



def test_f1_scalloped_square_rim_too_fine_is_explained_or_rebuilt(lfp):
    """Mike's trash bin (F1's named case): a rounded square with 90 scallops. At 0.2 mm wide even the fewest scallops
    (8: 2 per side) do not print → the same stack, a plain sentence with the heights that would print them, and a
    DETAIL warning for the diagnosis. At 1.5 mm wide → N′ scallops, a multiple of 4, evenly spaced, the square's
    symmetry kept."""
    from shapely import affinity
    from ajslice.optimize.contour import arc_scallops, detail_reasons
    small = _prism(_scalloped(_rounded_square(0.1), 90), 60)
    new, rep = registry.get("contour_harmonics")(small, lfp)
    assert new is small and rep.added_mm3 == 0.0
    s = rep.summary
    assert s.startswith("At this size the scalloped edge (90 scallops, 8 µm apart) is finer than one printed line, so "
                        "it prints as a smooth outline. Keeping 8 scallops needs the part ≈ "), s
    x, y = rep.params["height_for_min_mm"], rep.params["height_for_all_mm"]
    assert 0.12 < x < y and f"≈ {x:.2g} mm tall; all 90 need ≈ {y:.2g} mm." in s
    reasons = detail_reasons(small, lfp)
    assert len(reasons) == 1
    r = reasons[0]
    assert (r.code, r.severity, r.suggested_ops, r.k0, r.k1) == ("DETAIL", "warn", ("contour_harmonics",), 0, 59)
    assert r.detail["plain"] == s and r.detail["N"] == 90 and r.detail["count_min"] == 8
    assert r.detail["printable_count"] == 0 and r.detail["base_symmetry"] == 4
    # the printable-lobe rule at the reported heights: 8 scallops fit at x (and not much below), all 90 at y
    L = COV.bead_width_mm(lfp, 1)
    P = arc_scallops(small.sections[0].exterior)["perimeter"]
    h = rep.params["height_mm"]
    for n_s, hh in ((8, x), (90, y)):                                         # (the params are rounded to 1 µm)
        f = 1.01 * hh / h
        assert f * P / n_s >= 2 * L + lfp.clearance_at_mm(round(f * 60))
        f = 0.97 * hh / h
        assert f * P / n_s < 2 * L + lfp.clearance_at_mm(round(f * 60))

    big = _prism(_scalloped(_rounded_square(0.75), 90), 60)
    new, rep = registry.get("contour_harmonics")(big, lfp)
    n_new = rep.params["N_new"]
    assert new is not big and rep.params["N"] == 90 and n_new % 4 == 0 and 8 <= n_new < 90
    assert rep.params["base_symmetry"] == 4 and "90 scallops → " in rep.summary
    sec = new.sections[0]
    P = arc_scallops(big.sections[0].exterior)["perimeter"]
    assert P / n_new >= rep.params["p_min_um"] / 1000.0                        # every new scallop prints
    assert rep.params["depth_um"] >= COV.bead_width_mm(lfp, 1) * 1000 and rep.added_mm3 > 0
    assert affinity.rotate(sec, 90, origin=(0, 0)).symmetric_difference(sec).area < 1e-3 * sec.area   # 4-fold kept
    base = _rounded_square(0.75).exterior                                     # crests evenly spaced along the base
    xy = np.asarray(sec.exterior.coords)[:-1]
    sb = np.array([base.project(Point(q)) for q in xy])
    d = np.array([base.distance(Point(q)) * (1 if not _rounded_square(0.75).contains(Point(q)) else -1) for q in xy])
    o = np.argsort(sb)
    sb, d = sb[o], d[o]
    dd = np.convolve(np.r_[d[-5:], d, d[:5]], np.ones(11) / 11, mode="valid")
    top = dd > dd.min() + 0.75 * (dd.max() - dd.min())
    starts = np.flatnonzero(top & ~np.roll(top, 1))
    assert len(starts) == n_new                                                # N′ crests …
    gaps = np.diff(np.r_[sb[starts], sb[starts[0]] + base.length])
    assert gaps.std() / gaps.mean() < 0.05                                     # … evenly spaced
    L = COV.bead_width_mm(lfp, 1)
    assert d.min() > -0.003 and d.max() - d.min() >= L                       # valleys on the base, ≥ 1 line deep
    d0 = np.array([base.distance(Point(q)) * (1 if not _rounded_square(0.75).contains(Point(q)) else -1)
                   for q in np.asarray(big.sections[0].exterior.coords)[:-1]])
    assert d.max() <= d0.max() + L + 0.002                                   # crests ≤ 1 line past the original's
    asp0 = (d0.max() - d0.min()) * 90 / base.length                          # the same shape, only bigger, capped:
    want = max(min(asp0 * base.length / n_new, d0.max() + L), L)
    assert abs((d.max() - d.min()) / want - 1) < 0.2, (d.max() - d.min(), want)
    assert len(detail_reasons(big, lfp)) == 1                                  # still a warning: fewer than drawn


def test_diagnose_reports_a_scalloped_edge_finer_than_a_line(lfp):
    """candidates.diagnose carries F1's DETAIL warning (a small isolated call — B2 in B3's module)."""
    from ajslice.optimize.candidates import diagnose
    from ajslice.pipeline import slice_sections
    st = _prism(_scalloped(_rounded_square(0.1), 90, per=12), 4)
    d = diagnose(slice_sections(st, lfp, name="SYNTH_scallop_square"))
    det = [r for r in d.reasons if r.code == "DETAIL"]
    assert len(det) == 1 and det[0].severity == "warn" and "contour_harmonics" in d.suggested_ops
    assert "90 scallops" in det[0].detail["plain"] and "smooth outline" in det[0].detail["plain"]



def test_scallop_depth_shape_cap_and_floor():
    """depth = min(aspect × period, crest + margin × L), floored at amp_min_l × L; the floor wins a conflict."""
    from ajslice.optimize.contour import scallop_depth
    L = 0.0563
    assert scallop_depth(0.3, 0.3, 0.05, L) == (pytest.approx(0.09), "shape")        # the original's look, bigger
    assert scallop_depth(0.73, 0.262, 0.0235, L) == (pytest.approx(0.0235 + L), "cap")   # the cup: capped
    assert scallop_depth(0.05, 0.2, 0.01, L) == (pytest.approx(L), "floor")          # too shallow: one line
    assert scallop_depth(0.73, 0.262, 0.0, L, amp_min_l=1.0, crest_margin_l=0.3) == (pytest.approx(L), "floor")


# --------------------------------------------------------------------------- #
# QA fix round (docs/V10_QA_REPORT.md): M6 rotational fine variant, m10 size cap, m5 pitch per layer count,
# m3 joint sheets refused, p2 map labels clear of the pads, p8 wavy trim at the pass count's bead
# --------------------------------------------------------------------------- #
def _ring_slots_plate():
    """A SYNTHETIC rotational coaster: a 8 mm hexagon with 3-fold rings of radial slots (no translation repeat)."""
    hexagon = Polygon([(4 * math.cos(math.radians(a)), 4 * math.sin(math.radians(a))) for a in range(0, 360, 60)])
    slot = LineString([(-0.33, 0), (0.33, 0)]).buffer(0.165)
    holes = []
    for r in (0.93, 1.73, 2.53):
        n = int(round(2 * math.pi * r / 1.2))
        n -= n % 3
        for i in range(n):
            holes.append(shapely.affinity.rotate(shapely.affinity.translate(shapely.affinity.rotate(slot, 90), r, 0),
                                                 360.0 * i / n, origin=(0, 0)))
    return hexagon.difference(shapely.union_all(holes))


def _star_tiling_plate():
    """A SYNTHETIC tiling coaster: stars of three slots (three orientations) on a triangular lattice in a hexagon."""
    hexagon = Polygon([(4 * math.cos(math.radians(a)), 4 * math.sin(math.radians(a))) for a in range(0, 360, 60)])
    slot = LineString([(0.3, 0), (0.9, 0)]).buffer(0.125)
    inner = hexagon.buffer(-0.25)
    holes = []
    for i in range(-4, 5):
        for j in range(-4, 5):
            p = np.array([2.0 * i + 1.0 * j, math.sqrt(3) * j])
            for a in (90, 210, 330):
                h = shapely.affinity.translate(shapely.affinity.rotate(slot, a, origin=(0, 0)), *p)
                if inner.contains(h):
                    holes.append(h)
    return hexagon.difference(shapely.union_all(holes))


@pytest.mark.parametrize("plate", ["rings", "stars"])
def test_f2_fine_gives_more_smaller_cells_on_rotational_coasters(lfp, plate):
    """QA M6: the "more, smaller cells" variant changes the cell count upward on rotational patterns — rings get more
    rings of their outer slot, a tiling of a multi-hole motif (stars of slots) is tiled finer — keeping the rotational
    order, every strut ≥ 0.9 × its target; "fewer, larger" never adds holes."""
    from ajslice.optimize.pattern import STRUT_BEADS, detect_pattern, holes_of, motif_lattice
    sec = _ring_slots_plate() if plate == "rings" else _star_tiling_plate()
    st = _prism(sec, 60)
    det = detect_pattern(sec, COV.bead_width_mm(lfp, 1))
    ml = motif_lattice(det)
    if plate == "rings":
        assert det["kind"] == "rotational" and ml is None                    # no translation repeat
    else:
        assert ml is not None and len(ml["motif"]) == 3 and ml["matched"] == det["holes"]   # the star IS the cell
    n0 = det["holes"]
    _, util = registry.get("lattice_coarsen")(st, lfp, variant="utilization")
    new, fine = registry.get("lattice_coarsen")(st, lfp, variant="fine")
    assert util.elements_after["holes"] <= n0 < fine.elements_after["holes"], (util.summary, fine.summary)
    out = new.sections[0]
    assert len(holes_of(out)) == fine.elements_after["holes"]                 # no two new holes merged
    assert fine.elements_after["symmetry"] == det["symmetry"]
    assert fine.params["min_strut_um"] >= 0.9 * STRUT_BEADS["fine"] * COV.bead_width_mm(lfp, 1) * 1000
    assert fine.params["method"] == ("rings" if plate == "rings" else "motif tiling")
    assert Polygon(out.exterior).symmetric_difference(Polygon(sec.exterior)).area < 1e-9      # outline kept


def test_f2_fine_variant_is_capped_by_print_features(hexdisc, lfp):
    """QA m10: the 8 mm hex disc's fine lattice was 631 cells × 200 layers ≈ 389,000 features; capped at ≤ 50,000
    features (≈ 3 per hole and layer), said in the report, still more cells than "fewer, larger"."""
    from ajslice.optimize.pattern import MAX_FINE_FEATURES, PATHS_PER_HOLE_LAYER, holes_of
    new, rep = registry.get("lattice_coarsen")(hexdisc, lfp, variant="fine")
    n = len(holes_of(new.sections[0]))
    assert PATHS_PER_HOLE_LAYER * n * hexdisc.n_layers <= MAX_FINE_FEATURES
    assert rep.params["capped"] and rep.params["cells_uncapped"] > 500 and "capped" in rep.summary
    assert any("50,000" in w for w in rep.warnings) and n >= 0.8 * rep.params["max_cells"]   # fills the cap
    _, util = registry.get("lattice_coarsen")(hexdisc, lfp, variant="utilization")
    assert util.elements_after["holes"] < n


def test_pad_pitch_follows_the_layer_count_it_was_measured_at(p300):
    """QA m5: the pitch row's answer per layer count is kept (pad_pitch_by_layers) and an auto pad uses the one at its
    pass count (linear between, the nearest outside); pad_pitch_um (the smallest) stays the fallback."""
    import dataclasses
    from ajslice.generators import auto_pad_pitch
    prof = dataclasses.replace(p300, pad_pitch_um=40.0, pad_pitch_by_layers={"1": 40.0, "4": 60.0})
    assert [prof.pad_pitch_at_um(n) for n in (1, 2, 4, 16)] == [40.0, pytest.approx(46.667, abs=1e-3), 60.0, 60.0]
    assert auto_pad_pitch(1.0, 4, prof)["pitch_mm"] == pytest.approx(0.060)
    assert auto_pad_pitch(1.0, 1, prof)["pitch_mm"] == pytest.approx(0.040)
    assert dataclasses.replace(p300, pad_pitch_um=40.0).pad_pitch_at_um(4) == 40.0
    rows = CAL.sheet_rows(CAL.coupon(p300)[1])
    for r in rows:
        if r["group"] == "pitch" and r["measure"] == "dense":
            p = int(float(r["feature_id"][1:].split("x")[0]))
            r["measured"] = "yes" if p <= (40 if int(r["n_layers"]) == 1 else 60) else "no"
    entry = CAL.preset_table(CAL.fit(rows), 300, preset_id="T")["presets"]["T"]
    assert entry["pad_pitch_by_layers"] == {"1": 40.0, "4": 60.0} and entry["pad_pitch_um"] == 40.0


def test_calibrate_fit_refuses_a_joint_coupon_sheet(tmp_path, capsys):
    """QA m3: a joint-coupon sheet is not fitted silently as a calibration coupon.  v1.3 (H2, 2026-11-06):
    `calibrate-fit` now fits it as the joint coupon (as `gen joint-coupon --fit` does, saying so) — never as a
    calibration coupon: the preset it writes has the joint values only."""
    from ajslice.cli import main
    from ajslice.joint_coupon import SHEET_COLUMNS
    p = tmp_path / "Joint_Coupon_joint_measurements.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        w.writerow({c: "" for c in SHEET_COLUMNS} | {"feature_id": "J1", "group": "joint", "measure": "gap_open",
                                                    "measured": "yes"})
    assert CAL.is_joint_sheet(CAL.read_sheet(p))
    with pytest.raises(CAL.JointSheetError):
        CAL.fit(p)
    # v1.3 (H2, 2026-11-06): was `!= 0` with the message on stderr and no file written
    assert main(["calibrate-fit", str(p), "--base", "300-LFP", "--id", "J", "--out", str(tmp_path / "t.json")]) == 0
    out = capsys.readouterr().out
    assert "this is a joint-coupon sheet" in out and "gen joint-coupon --fit" in out
    import json as _json
    e = _json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))["presets"]["J"]
    base = ProcessProfile.from_nozzle("300-LFP")
    assert e["layer_height_um"] == base.layer_height_um and "calibration" not in e        # not a calibration fit


def test_coupon_map_labels_sit_clear_of_the_pads(nmc):
    """QA p2: the feature map puts each label above its feature's own drawing, not on the spiral pads' lines."""
    plan, feats = CAL.coupon(nmc)
    for f in feats:
        x, y = CAL.map_label_xy(plan, f)
        if f.group in ("pad", "pitch"):
            spiral = [pf for pf in plan.paths if pf.id.split("_k")[0] == f.id]
            top = max(float(COV.bulge_polyline(pf.vertices, pf.bulges, pf.closed)[:, 1].max()) for pf in spiral)
            assert x == f.xy_mm[0] and y >= top - 1e-9 and y > f.xy_mm[1] + 0.1, f.id


def test_wavy_trim_insets_by_the_bead_at_the_pass_count(lfp):
    """QA p8: at 20 passes of 300-LFP the bead is ~126 µm: the trim circle is inset by half of it (not L/2 of one
    layer), so the 20-pass bead stays inside the circle; stubs shorter than a line are kept (AutoCAD's TRIM) and
    counted in the header."""
    from ajslice.generators import wavy_wall
    R = 2.0
    plan = wavy_wall(2 * R, 20, lfp, trim=True)
    w20 = lfp.line_width_at_um(20) / 1000.0
    worst = max(float(np.hypot(*COV.bulge_polyline(pf.vertices, pf.bulges, False, tol_mm=0.0002).T).max())
                for pf in plan.paths if pf.kind == "wall")
    assert worst + w20 / 2 <= R + 1e-6                                     # the 20-pass bead's edge inside the circle
    assert f"half the {w20 * 1000:.0f} um bead at 20 pass(es)" in plan.scale_note
    one = wavy_wall(2 * R, 1, lfp, trim=True)                               # 1 pass: the 1-layer line, as before
    assert f"half the {lfp.line_width_mm * 1000:.0f} um bead at 1 pass(es)" in one.scale_note
    if "shorter than one line width" in plan.scale_note:
        assert "kept, like AutoCAD's trim" in plan.scale_note
    short = [pf for pf in plan.paths if pf.kind == "wall" and len(pf.vertices) == 2]
    assert all(math.dist(*pf.vertices) > 0 for pf in short)
