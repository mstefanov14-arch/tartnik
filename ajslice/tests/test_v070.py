"""
v0.7.0 — the NMC calibration coupon (printed 2026-10-28, 0.25 mm/s, FR 2.5) and his answers (2026-10-29: the
angle-array suffix is the speed; rapid travel 12 mm/s; "assume heights off of the taller structures"; "make whatever
changes are needed for the software"):

* the measured 300-NMC preset (pillars 3.59 µm per drop, walls 2.74, fills 1.35 µm per layer; widths by layers;
  clearance 75 µm at 10 layers; critical angle 69.1°; lean step 1.155 µm per drop; rapid 12 mm/s);
* growth matching (slicer.growth), the STEP rule, the height-aware clearance;
* the nearest / chain print order with travel time (lisp.order);
* calibrate-fit from the tallest structures; the v0.7 coupon (height-sorted layout, one pad path per layer, P100 =
  the 90° reference).

Geometry here is synthetic (parametric plans / extruded shapely shapes); the NMC numbers are ours, measured from
the images.
"""
from __future__ import annotations

import csv
import io
import math

import pytest

from ajslice import __version__
from ajslice import calibration as C
from ajslice.lisp import emit_lisp
from ajslice.lisp.order import (layer_entities, plan_start, plan_travel, reversed_path, rotated_path)
from ajslice.model import BuildPlan, Column, PathFeature, ProcessProfile, Severity
from ajslice.rules.constraints import bulge_points, check_columns, path_clearance_mm, run_all_checks
from ajslice.slicer.growth import apply_growth, growth_ratios, passes_at


@pytest.fixture
def nmc():
    return ProcessProfile.from_nozzle("300-NMC")


@pytest.fixture
def lfp():
    return ProcessProfile.from_nozzle(300)


# --------------------------------------------------------------------------- #
# the measured preset
# --------------------------------------------------------------------------- #
def test_nmc_preset_carries_the_measured_values(nmc):
    assert nmc.layer_height_um == pytest.approx(3.59) and nmc.pillar_drop_um == pytest.approx(3.59)
    assert nmc.path_layer_um == pytest.approx(2.74) and nmc.fill_layer_um == pytest.approx(1.35)
    assert nmc.line_width_um == pytest.approx(56.3) and nmc.clearance_um == 75 and nmc.clearance_layers == 10
    assert nmc.critical_angle_deg == pytest.approx(69.1) and nmc.max_lean_step_um == pytest.approx(1.155)
    assert nmc.rapid_speed_mm_s == 12.0
    prov = "\n".join(nmc.provenance_lines())
    # 2026-12-13 (1.9): the preset note states the rule in plain words, not as a quote
    assert "heights from the taller structures" in prov and "[ASSUMED] user estimate" not in prov
    assert nmc.growth_differs() and not ProcessProfile.from_nozzle(300).growth_differs()


def test_width_and_clearance_grow_with_the_stack(nmc, lfp):
    assert nmc.line_width_at_um(1) == pytest.approx(56.3) and nmc.line_width_at_um(10) == pytest.approx(104)
    assert 104 < nmc.line_width_at_um(20) < 133                       # log-linear between the table's points
    assert nmc.line_width_at_um(500) == pytest.approx(162)             # held at the tallest measured stack
    assert nmc.clearance_at_um(10) == pytest.approx(75)
    assert nmc.clearance_at_um(50) == pytest.approx(75 + 162 - 104)
    assert nmc.clearance_at_um(1) == pytest.approx(30)                 # floor: the min trace
    assert lfp.line_width_at_um(50) == pytest.approx(55) and lfp.clearance_at_um(500) == pytest.approx(60)


def test_the_v06_preset_and_rapid_speed(lfp):
    assert lfp.layer_height_um == 2.0 and lfp.pillar_drop_um is None and lfp.max_lean_step_um is None
    assert lfp.rapid_speed_mm_s == 12.0 and lfp.max_dx_mm() == pytest.approx(0.002 / math.tan(math.radians(40)))


# --------------------------------------------------------------------------- #
# growth matching
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ratio", [1.0, 1.31, 2.66, 0.76, 2.0])
def test_pass_schedule_keeps_up_with_the_layers(ratio):
    n = [passes_at(k, ratio) for k in range(200)]
    for K in (1, 7, 50, 200):
        assert abs(sum(n[:K]) - K * ratio) <= 0.5 + 1e-9               # never more than half a pass behind / ahead
    assert min(n) >= 0 and (ratio != 1.0 or set(n) == {1})


def _plan(profile, n=20):
    """A wall, a filled pad (outline + fill of the same slice polygon) and a pillar, n layers."""
    plan = BuildPlan(name="G", profile=profile)
    for k in range(n):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(0, 0), (0.5, 0)], bulges=[0, 0], id=f"W{k}_0_0"))
        plan.paths.append(PathFeature(k=k, kind="outline", vertices=[(1.0, 0), (1.4, 0)], bulges=[1, 1], closed=True,
                                      id=f"O{k}_1"))
        plan.paths.append(PathFeature(k=k, kind="fill", vertices=[(1.1, 0), (1.3, 0)], bulges=[0, 0], id=f"F{k}_1_0"))
    plan.columns.append(Column(id="P", centers=[(k, 2.0, 0.0) for k in range(n)], radius_mm=0.015))
    return plan


def test_growth_repeats_walls_and_whole_filled_sections(nmc):
    plan = _plan(nmc)
    n0 = plan.predicted_features()
    rep = apply_growth(plan, "auto")
    r = growth_ratios(nmc)
    assert rep["applied"] and r["pillar"] == 1.0
    walls = [p for p in plan.paths if p.kind == "wall"]
    outl = [p for p in plan.paths if p.kind == "outline"]
    fill = [p for p in plan.paths if p.kind == "fill"]
    assert abs(len(walls) - 20 * 3.59 / 2.74) <= 1 and abs(len(fill) - 20 * 3.59 / 1.35) <= 1
    assert len(outl) == len(fill)                                       # the outline goes with its fill
    assert all("_r" in p.id for p in plan.paths if p.repeat) and rep["features_after"] == plan.predicted_features()
    assert rep["features_before"] == n0 and len(plan.columns[0].centers) == 20


def test_growth_off_and_presets_without_rates_change_nothing(nmc, lfp):
    for prof, mode in ((nmc, "off"), (lfp, "auto")):
        plan = _plan(prof)
        n0 = plan.predicted_features()
        assert not apply_growth(plan, mode)["applied"] and plan.predicted_features() == n0
    with pytest.raises(ValueError):
        apply_growth(_plan(lfp), "sometimes")


def test_pillars_skip_or_double_drops_when_the_layer_is_not_the_drop(tmp_path):
    thin = ProcessProfile.from_nozzle("300-NMC", layer_height_um=2.74)            # walls' rate: pillars outgrow it
    plan = _plan(thin, 40)
    rep = apply_growth(plan, "auto")
    c = plan.columns[0]
    assert rep["drops_skipped"] > 0 and c.n_drops == pytest.approx(40 * 2.74 / 3.59, abs=1)
    assert len(c.centers) == 40 and sum(1 for v in c.extra_drops.values() if v == -1) == rep["drops_skipped"]
    from ajslice.lisp import count_entities
    assert count_entities(emit_lisp(plan, tmp_path / "thin").text)["Arc"] == c.n_drops
    assert plan.predicted_features() == c.n_drops + len(plan.paths)
    thick = ProcessProfile.from_nozzle("300-NMC", layer_height_um=7.18)           # two drops per layer
    plan = _plan(thick, 10)
    rep = apply_growth(plan, "auto")
    assert rep["drops_added"] == 10 and plan.columns[0].n_drops == 20
    from ajslice.lisp import count_entities
    text = emit_lisp(plan, tmp_path).text
    ents = count_entities(text)
    assert ents["Arc"] == 20 and plan.predicted_features() == ents["Arc"] + len(plan.paths)


# --------------------------------------------------------------------------- #
# STEP and the height-aware clearance
# --------------------------------------------------------------------------- #
def _leaner(profile, dx_um, n=30):
    plan = BuildPlan(name="L", profile=profile)
    plan.columns.append(Column(id="A", centers=[(k, k * dx_um / 1000.0, 0.0) for k in range(n)], radius_mm=0.015))
    return plan


def test_step_rule_fails_past_the_measured_step_and_only_there(nmc, lfp):
    codes = lambda plan: {f.code for f in check_columns(plan) if f.severity == Severity.FAIL}
    assert codes(_leaner(nmc, 1.10)) == set()
    assert codes(_leaner(nmc, 1.25)) == {"STEP"}                  # 70.8° — steeper than critical, but too far per drop
    assert codes(_leaner(nmc, 1.40)) == {"ANGLE"}                 # below 69.1°: one flag per step, not two
    assert codes(_leaner(lfp, 1.68)) == set()                     # no measured step limit in the v0.6 preset


@pytest.mark.parametrize("layer_um, dx_um, fails, emitted_um", [
    (5.0, 1.55, True, 1.55),      # extra drops sit at the same centre: the layer's whole step is one drop's step
    (5.0, 1.10, False, 1.10),
    (2.74, 0.85, True, 1.70),     # a left-out drop puts two layer steps into the next printed drop
    (2.74, 0.55, False, 1.10),
    (3.59, 1.20, True, 1.20),
])
def test_step_rule_checks_the_drops_growth_matching_prints(layer_um, dx_um, fails, emitted_um):
    """Review 2026-10-29 (#2): the limit holds per PRINTED drop, before and after growth matching."""
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=layer_um)
    plan = _leaner(p, dx_um, 40)
    plan.growth_mode = "auto"
    codes = lambda: {f.code for f in check_columns(plan) if f.severity == Severity.FAIL}
    assert ("STEP" in codes()) is fails
    apply_growth(plan, "auto")
    c = plan.columns[0]
    seq = [(x, y) for (k, x, y) in c.centers for _ in range(c.drops_at(k))]
    worst = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(seq, seq[1:])) * 1000.0
    assert worst == pytest.approx(emitted_um, abs=1e-6)
    assert ("STEP" in codes()) is fails                           # after growth: the applied schedule
    assert (p.max_dx_mm() * 1000.0 >= dx_um - 1e-9) is (not fails)


def test_skipped_drops_keep_the_lean_report_and_slicing_intact(synth):
    """Review 2026-10-29 (#1): left-out drops crashed the lean report (centres shortened, lean_deg not)."""
    from ajslice.pipeline import slice_stl
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=2.74)
    res = slice_stl(synth("SYNTH_cyl_tilt30_d60_h400"), p, workers=1)
    c = res.plan.columns[0]
    assert res.plan.growth["drops_skipped"] > 0
    assert len(c.lean_deg) == len(c.centers) - 1
    row = res.lean_report[0]
    assert row["n_arcs"] == c.n_drops and any(k == row["min_lean_k"] for (k, _, _) in c.centers)


def test_path_clearance_grows_with_the_plans_height(nmc):
    short, tall = _plan(nmc, 10), _plan(nmc, 60)
    assert path_clearance_mm(short) * 1000 == pytest.approx(75)
    assert path_clearance_mm(tall) * 1000 == pytest.approx(133)
    from ajslice.model import SliceLayer
    plan = BuildPlan(name="Pair", profile=nmc, layers=[SliceLayer(k, k * 0.00359) for k in range(60)])
    for k in range(60):                                            # two walls 100 µm apart edge to edge
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(0, 0), (0.6, 0)], bulges=[0, 0], id=f"a{k}"))
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(0, 0.1563), (0.6, 0.1563)], bulges=[0, 0],
                                      id=f"b{k}"))
    flags = [f for f in run_all_checks(plan) if f.code == "CLEARANCE"]
    assert flags and "(clearance at 60 layers)" in flags[0].message


# --------------------------------------------------------------------------- #
# print order and travel
# --------------------------------------------------------------------------- #
def _printed_coupon(profile):
    """The NMC coupon as printed (v0.5.2 code trimmed to 100 layers) — rebuilt from its .lsp: 3 lines, walls
    10/25/50, pillars 25/50/100, pads 4/8/16, gap comb 30–120 µm, angle columns 90–40° (geometry checked against its
    PRG)."""
    from ajslice.lisp.order import plan_travel  # noqa: F401
    plan = BuildPlan(name="Coupon", profile=profile)     # 2026-12-13 (1.9): a neutral plan name (no person)
    S, lw = 0.5, profile.line_width_mm

    def line(fid, k, a, b):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[a, b], bulges=[0.0, 0.0], id=f"{fid}_k{k}"))
    line("M", 0, (-0.4, 0.2), (-0.4, -0.4))
    plan.paths[-1].vertices.append((0.2, -0.4)); plan.paths[-1].bulges.append(0.0)
    for i in range(3):
        line(f"L{i}", 0, (0.0, 0.25 * i), (1.5, 0.25 * i))
    for i, n in enumerate((10, 25, 50)):
        for k in range(n):
            line(f"W{n}", k, (i * 1.0, 1.0), (i * 1.0 + 0.6, 1.0))
    for i, n in enumerate((25, 50, 100)):
        plan.columns.append(Column(id=f"P{n}", centers=[(k, i * S, 2.0) for k in range(n)], radius_mm=0.015))
    R, step = 0.2, math.radians(3.0)
    dr = 0.1 / 120.0
    for i, n in enumerate((4, 8, 16)):
        cx, cy = R + i * 1.0, 3.2
        verts, bul, rr, th = [], [], R, 0.0
        while rr > dr * 2:
            verts.append((cx + rr * math.cos(th), cy + rr * math.sin(th))); bul.append(math.tan(step / 4)); rr -= dr; th += step
        bul[-1] = 0.0
        for k in range(n):
            plan.paths.append(PathFeature(k=k, kind="outline", vertices=[(cx - R, cy), (cx + R, cy)], bulges=[1, 1],
                                          closed=True, id=f"Do{n}_k{k}"))
            plan.paths.append(PathFeature(k=k, kind="fill", vertices=list(verts), bulges=list(bul), id=f"Ds{n}_k{k}"))
    for i, g in enumerate((30, 45, 60, 75, 90, 120)):
        xa, xb = i * 1.0, i * 1.0 + g / 1000.0 + lw
        for k in range(10):
            line(f"G{g}a", k, (xa, 4.3), (xa, 5.1)); line(f"G{g}b", k, (xb, 4.3), (xb, 5.1))
    for i, dx in enumerate((0.0, 0.728, 1.155, 1.678, 2.384)):
        x0 = i * 0.75
        plan.columns.append(Column(id=f"A{i}", centers=[(k, x0 + k * dx / 1000.0, 5.6) for k in range(100)],
                                   radius_mm=0.015))
    return plan


def test_rows_order_reproduces_the_coupon_prg_travel_and_nearest_beats_it(lfp):
    """His CalibrationCoupon_0.25_2.5FR.prg moved 1,568.15 mm between its 940 features (ours, parsed): the rows order
    of the same plan gives that within a few mm; nearest is shorter, chain shortest."""
    plan = _printed_coupon(lfp)
    assert plan.predicted_features() == 940
    rows, near, chain = (plan_travel(plan, order=o)["travel_mm"] for o in ("rows", "nearest", "chain"))
    assert rows == pytest.approx(1568.15, abs=5.0)
    assert chain < near < rows and chain < 0.65 * rows


def test_nearest_on_a_grid_is_the_row_boustrophedon(lfp):
    plan = BuildPlan(name="Grid", profile=lfp, order="nearest")
    for r in range(3):
        for c in range(4):
            plan.columns.append(Column(id=f"p{r}{c}", centers=[(0, c * 0.5, r * 0.5)], radius_mm=0.015))
    ents, _, _ = layer_entities(plan, 0, start=plan_start(plan))
    xy = [(round(e.cx, 3), round(e.cy, 3)) for e in ents]
    assert xy == [(0, 0), (0.5, 0), (1, 0), (1.5, 0), (1.5, 0.5), (1, 0.5), (0.5, 0.5), (0, 0.5),
                  (0, 1), (0.5, 1), (1, 1), (1.5, 1)]


def test_reversed_and_rotated_paths_are_the_same_geometry():
    v = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    b = [0.4, 0.0, -0.7, 0.0]
    rv, rb = reversed_path(v, b)
    fwd = bulge_points(v, b, False)
    back = bulge_points(rv, rb, False)
    assert all(math.dist(p, q) < 1e-9 for p, q in zip(fwd, reversed(back)))
    cv, cb = rotated_path(v, b, 2)
    key = lambda pts: {(round(x, 9), round(y, 9)) for x, y in pts}
    assert key(bulge_points(cv, cb, True)) == key(bulge_points(v, b, True))


def test_header_reports_order_travel_and_time(nmc, tmp_path):
    plan, _ = C.coupon(nmc)
    text = emit_lisp(plan, tmp_path).text
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    from pathlib import Path
    proj = tomllib.loads((Path(C.__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]["version"]
    assert f"generated by ajslice {__version__}" in text and __version__ == proj
    assert "nearest feature next" in text and "travel" in text and "at 12 mm/s" in text
    # v0.8: the presets carry a shutter-time baseline (the run times 2026-10-30) — counted and marked [ASSUMED]
    flat = " ".join(line.lstrip(";").strip() for line in text.splitlines())        # the header wraps its lines
    assert "shutter cycles x 0.2 s [ASSUMED baseline]" in flat
    assert "layer height 3.59 um measured" in text


# --------------------------------------------------------------------------- #
# coupon v2 and calibrate-fit
# --------------------------------------------------------------------------- #
def test_v07_coupon_layout_pads_and_vertical_reference(lfp):
    plan, feats = C.coupon(lfp)
    ids = {c.id for c in plan.columns}
    assert "A90" not in ids and "P100" in ids                       # the 100-drop pillar is the 90° column
    pads = [p for p in plan.paths if p.id.startswith("D16_")]
    assert len(pads) == 16 and all(p.kind == "fill" for p in pads)   # outline + spiral: ONE path per layer
    assert plan.order == "nearest"
    # v1.6 (2026-11-11; the M2 / M5 / M6 of 2026-11-10 add four rows — ledges, Arc stroke, wall ladder by
    # layers, tall gap comb): the travel, feature and time bounds below are the 1.5 coupon's, checked on it
    # (`v16_rows=False`, the same coupon as before); the new rows add 815 features and the whole coupon stays under
    # The hour (total estimate, ours).  Before: these lines ran on `C.coupon(lfp)` itself.
    from ajslice.pipeline import print_time_block
    assert plan.predicted_features() == 3 + 1 + 185 + 375 + 28 + 160 + 700 + 25 + 815
    assert print_time_block(plan, plan_travel(plan))["total_seconds"] < 60 * 60
    plan = C.coupon(lfp, v16_rows=False)[0]
    # the v0.7 coupon (1,452 features, 200 layers) travels less than the 940-feature coupon as printed
    tr = plan_travel(plan)["travel_mm"]
    assert tr <= plan_travel(plan, order="rows")["travel_mm"] and tr < 0.75 * 1568.15
    # v1.0 (B2): + the pad pitch row, 5 pitches at 1 and 4 layers = 25 features; the auto (dense) pad pitch and the
    # row add ≈ 7 min of deposition (no more than half an hour to an hour)
    assert plan.predicted_features() == 3 + 1 + 185 + 375 + 28 + 160 + 700 + 25
    assert 15 * 60 <= print_time_block(plan)["seconds"] <= 40 * 60
    with_a90 = C.coupon(lfp, pillar_drops=(25, 50))[0]
    assert "A90" in {c.id for c in with_a90.columns}                # no pillar of the sweep's height → A90 kept


def test_sweep_centres_on_a_known_step_limit(nmc):
    assert C.sweep_around_step(nmc) == (81.0, 76.5, 72.5, 68.5, 64.5, 57.5)    # rounded UP: never past its factor
    plan, feats = C.coupon(nmc)
    assert [f.value for f in feats if f.group == "angle"] == [81.0, 76.5, 72.5, 68.5, 64.5, 57.5]
    from ajslice.rules.constraints import run_all_checks
    run_all_checks(plan)
    stepped = {f.feature_id for f in plan.flags if f.code in ("STEP", "ANGLE") and f.severity == Severity.FAIL}
    assert stepped == {"A68.5", "A64.5", "A57.5"}                 # the ×1.0 column (72.5°, 1.13 µm) stands


_NMC_SHEET = [   # ours, from the NMC coupon images (2026-10-28): the rows calibrate-fit uses
    ("L1", "line", 1, "", "width", 54), ("L2", "line", 1, "", "width", 56), ("L3", "line", 1, "", "width", 59),
    ("W10", "wall", 10, "", "width", 123), ("W25", "wall", 25, "", "width", 152), ("W50", "wall", 50, "", "width", 181),
    ("W10", "wall", 10, "", "height", ""), ("W25", "wall", 25, "", "height", ""), ("W50", "wall", 50, "", "height", 137),
    ("P25", "pillar", 25, "", "height", 98), ("P50", "pillar", 50, "", "height", 186),
    ("P100", "pillar", 100, "", "height", 359),
    ("D4", "pad", 4, "", "thickness", 5.5), ("D8", "pad", 8, "", "thickness", 10.8), ("D16", "pad", 16, "", "thickness", ""),
    ("G30", "gap", 10, "", "open", "no"), ("G45", "gap", 10, "", "open", "no"), ("G60", "gap", 10, "", "open", "no"),
    ("G75", "gap", 10, "", "open", "yes"), ("G90", "gap", 10, "", "open", "yes"), ("G120", "gap", 10, "", "open", "yes"),
    ("G60", "gap", 10, "", "width", 104), ("G75", "gap", 10, "", "width", 104), ("G90", "gap", 10, "", "width", 104),
    ("A90", "angle", 100, "pillar leaning 90° (0 µm/layer at the 2 µm layer estimate)", "stands", "yes"),
    ("A70", "angle", 100, "pillar leaning 70° (0.728 µm/layer at the 2 µm layer estimate)", "stands", "yes"),
    ("A60", "angle", 100, "pillar leaning 60° (1.155 µm/layer at the 2 µm layer estimate)", "stands", "yes"),
    ("A50", "angle", 100, "pillar leaning 50° (1.678 µm/layer at the 2 µm layer estimate)", "stands", "no"),
    ("A40", "angle", 100, "pillar leaning 40° (2.384 µm/layer at the 2 µm layer estimate)", "stands", "no"),
    ("A90", "angle", 100, "", "lean", 89.2), ("A70", "angle", 100, "", "lean", 77.2),
    ("A60", "angle", 100, "", "lean", 69.1), ("A50", "angle", 100, "", "lean", 65),
]


def test_calibrate_fit_of_the_coupon_sheet_gives_the_shipped_preset(nmc):
    rows = [dict(feature_id=a, group=b, n_layers=c, design=d, measure=e, unit="", measured=f, notes="")
            for a, b, c, d, e, f in _NMC_SHEET]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=C.SHEET_COLUMNS)
    w.writeheader(); w.writerows(rows)
    res = C.fit(buf.getvalue())
    e = C.preset_table(res, 300, preset_id="fit", ink="NMC", when="2026-10-28")["presets"]["fit"]
    assert e["layer_height_um"] == pytest.approx(nmc.layer_height_um, abs=0.005)
    assert e["path_layer_um"] == pytest.approx(nmc.path_layer_um, abs=0.005)
    assert e["fill_layer_um"] == pytest.approx(nmc.fill_layer_um, abs=0.005)
    assert e["line_width_um"] == pytest.approx(nmc.line_width_um, abs=0.05)
    assert {int(k): v for k, v in e["line_width_by_layers"].items()} == pytest.approx(
        {int(k): v for k, v in nmc.line_width_by_layers.items()}, abs=0.5)
    assert e["clearance_um"] == nmc.clearance_um and e["clearance_layers"] == nmc.clearance_layers
    assert e["critical_angle_deg"] == pytest.approx(nmc.critical_angle_deg)
    assert e["max_lean_step_um"] == pytest.approx(nmc.max_lean_step_um)
    assert res.critical_angle_basis == "printed lean" and res.critical_angle_design_deg == 60


# --------------------------------------------------------------------------- #
# pipeline, app helper
# --------------------------------------------------------------------------- #
def test_pipeline_matches_growth_and_reports_travel(nmc):
    from shapely.geometry import Point, box
    from shapely.ops import unary_union
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.tests._extrude import extrude
    geom = unary_union([box(0, 0, 0.6, 0.6).difference(box(0.1, 0.1, 0.5, 0.5)), Point(0.3, 1.2).buffer(0.25, 32)]
                       + [Point(0.9 + 0.3 * i, 0.3).buffer(0.02, 16) for i in range(3)])
    res = slice_mesh_obj(extrude(geom, 0.1), nmc, name="Mix")
    s = res.summary()
    assert s["growth"]["applied"] and s["growth"]["paths_added"] > 0 and s["order"] == "nearest"
    assert s["print_time"]["travel_mm"] > 0 and s["print_time"]["rapid_speed_mm_s"] == 12.0
    assert any(f.code == "GROWTH" for f in res.plan.flags)
    off = slice_mesh_obj(extrude(geom, 0.1), nmc, name="Mix", growth="off", order="rows").summary()
    assert not off["growth"]["applied"] and off["predicted_features"] < s["predicted_features"]
    with pytest.raises(ValueError):
        slice_mesh_obj(extrude(geom, 0.1), nmc, order="spiral")


def test_app_passes_order_and_growth_only_when_not_default(monkeypatch, tmp_path):
    from ajslice.ui import _helpers as H
    import ajslice.pipeline as P
    seen = {}

    def fake(path, profile, **kw):
        seen.update(kw)
        raise ValueError("stop")
    monkeypatch.setattr(P, "slice_stl", fake)
    H.run_pipeline(tmp_path / "x.stl", ProcessProfile.from_nozzle(300), target_height_mm=None, passes=1, cal_box_mm=None)
    assert "order" not in seen and "growth" not in seen
    H.run_pipeline(tmp_path / "x.stl", ProcessProfile.from_nozzle(300), target_height_mm=None, passes=1, cal_box_mm=None,
                   order="chain", growth="off")
    assert seen["order"] == "chain" and seen["growth"] == "off"
    info = H.print_time_info({"print_time": {"seconds": 600.0, "path_length_mm": 150.0, "arc_length_mm": 0.0,
                                             "polyline_length_mm": 150.0, "passes": 1, "scan_speed_mm_s": 0.25,
                                             "travel_mm": 900.0, "travel_seconds": 75.0, "rapid_speed_mm_s": 12.0,
                                             "order": "nearest", "shutter_cycles": 1000, "total_text": "~11 min"}})
    assert "travel 900.0 mm" in info["help"] and "Est. print time" in info["line"]


# --------------------------------------------------------------------------- #
# review 2026-10-29: DXF archive, tour cache, fit robustness, path guard
# --------------------------------------------------------------------------- #
def test_dxf_archive_matches_the_lsp_order_and_drops(tmp_path):
    from ajslice.lisp.dxf import dxf_entities, emit_dxf
    from ajslice.lisp import count_entities
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=5.0)
    plan = _plan(p, 16)
    plan.order = "nearest"
    apply_growth(plan, "auto")
    text = emit_lisp(plan, tmp_path).text
    ents = dxf_entities(emit_dxf(plan, tmp_path))
    assert sum(1 for e in ents if e["type"] == "ARC") == count_entities(text)["Arc"] > 16
    assert sum(1 for e in ents if e["type"] == "LWPOLYLINE" and e["layer"] != "CALIB_BOX") == len(plan.paths)


def test_tour_cache_tells_an_open_path_from_a_closed_ring(lfp):
    """Review 2026-10-29 (#4): same ends and vertex count, open vs closed, four layers apart (same arc phase)."""
    from ajslice.lisp.order import layer_entities
    plan = BuildPlan(name="C", profile=lfp)
    ring = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    plan.paths.append(PathFeature(k=0, kind="wall", vertices=list(ring), bulges=[0.0] * 4, closed=False))
    plan.paths.append(PathFeature(k=4, kind="outline", vertices=list(ring), bulges=[0.0] * 4, closed=True))
    for pf in (plan.paths[0], plan.paths[1]):
        plan.paths.append(PathFeature(k=pf.k, kind="wall", vertices=[(5.0, 5.0), (6.0, 5.0)], bulges=[0.0, 0.0]))
    cache: dict = {}
    for k in (0, 4):
        mine = [pf for pf in plan.paths if pf.k == k]
        got, _, _ = layer_entities(plan, k, order="nearest", paths=mine, start=(0.0, 0.0), cache=cache)
        ref, _, _ = layer_entities(plan, k, order="nearest", paths=mine, start=(0.0, 0.0))
        assert [(e.closed, e.vertices) for e in got] == [(e.closed, e.vertices) for e in ref]
    assert any(e.closed for e in got)


def test_fit_skips_rows_with_a_blank_layer_count():
    rows = [dict(feature_id=a, group=b, n_layers=c, design=d, measure=e, unit="", measured=f, notes="")
            for a, b, c, d, e, f in _NMC_SHEET]
    for r in rows:
        if r["feature_id"] == "W25":
            r["n_layers"] = ""
    res = C.fit(rows)
    assert res.wall_rate is not None and res.line_width_um == pytest.approx(56.33, abs=0.01)


def test_a_one_layer_feature_is_never_skipped_away(lfp):
    """< 0.5 passes per layer would print a 1-layer line on no layer: it keeps its one pass."""
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=1.0)          # walls 2.74 → 0.36 passes per layer
    plan = BuildPlan(name="G", profile=p)
    plan.paths.append(PathFeature(k=0, kind="wall", vertices=[(0.0, 0.0), (1.0, 0.0)], bulges=[0.0, 0.0], id="L1"))
    apply_growth(plan, "match")
    assert len(plan.paths) == 1


def test_growth_is_never_applied_twice(nmc):
    plan = _plan(ProcessProfile.from_nozzle("300-NMC", layer_height_um=5.0), 10)
    a = apply_growth(plan, "auto")
    n = plan.predicted_features()
    b = apply_growth(plan, "auto")
    assert plan.predicted_features() == n and b["features_after"] == a["features_after"]


def test_sliced_walls_still_skip_layers_below_the_wall_rate(synth):
    """Review 2026-10-29 (follow-up #1): the keep-one guard must not undo the skips of a sliced wall (per-layer keys)."""
    from ajslice.pipeline import slice_stl
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=2.0)        # walls 2.74 µm → 0.73 passes per layer
    g = slice_stl(synth("SYNTH_wall_w100_l1000_h100"), p, workers=1).plan.growth
    assert g["paths_skipped"] == 14 and g["features_after"] == 36


def test_render_scene_draws_the_printed_drops():
    from ajslice.generators import pillar_grid
    from ajslice.render.scene_json import plan_to_scene
    for lh in (2.74, 5.0):
        plan = pillar_grid(ProcessProfile.from_nozzle("300-NMC", layer_height_um=lh), 20, 0.2, 2,
                           col_dx_mm=[0.0, 0.0], name="G")
        apply_growth(plan, "auto")
        assert plan_to_scene(plan)["n_arcs"] == plan.predicted_features()


def test_sweep_steps_its_factors_at_an_overridden_layer_height():
    """The coupon turns an angle into a step with the LAYER height (one drop per layer)."""
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=2.0)
    for a, f in zip(C.sweep_around_step(p), C.SWEEP_STEP_FACTORS):
        step = 2.0 / math.tan(math.radians(a))
        assert step <= f * p.max_lean_step_um + 1e-9 and step > 0.9 * f * p.max_lean_step_um
