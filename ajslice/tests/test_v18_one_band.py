"""1.8 F2 (triage items 3 and 4; docs/v1.8/ONE_BAND.md): the two rules brought in line with
their written form.

* Item 4 — a drop column gets the warning band of RULES P-4, as any section: a step whose printed drop juts past the
  allowed step δ is a warning up to 3 δ when the column over the last 2-5 layers stays within the angle, a FAIL from
  3 δ or without such a window; a drop that grows or shrinks is judged by its printed disc.
* Item 3 — one clearance for every pair of printed edges, the one grown with the stack height (pillar–pillar and
  converging columns included).

Every shape is SYNTHETIC, built in code, at presets 300 (the values: 30 µm droplet, 2 µm layer, 40°) and 300-LFP.
Each column verdict is also measured with the rule module (`rules.morph`: printed discs and `reaches_beyond`), which
does not use the changed code.  Numbers are ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
from shapely.geometry import Point

from ajslice.model import BuildPlan, Column, PathFeature, ProcessProfile, Severity, printed_arc_radius_for
from ajslice.rules import morph as M
from ajslice.rules.constraints import (check_column_clearance, check_columns, check_convergence,
                                       check_path_clearance, run_all_checks)

PRESETS = ("300", "300-LFP")


def _prof(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)
    return ProcessProfile.from_nozzle("300-LFP")


def _delta(p: ProcessProfile) -> float:
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _angle(plan: BuildPlan):
    return [f for f in check_columns(plan) if f.code == "ANGLE"]


def _module_verdict(p: ProcessProfile, col: Column, k1: int) -> str:
    """The rule module's verdict on the step onto layer k1 (as `MORPH_AGREEMENT.md` measured it): printed discs,
    `reaches_beyond` δ / 3 δ, then the window j = 5 … 2 on the column's own discs."""
    R = M.rules_from_profile(p)
    q, eps = R.quad_segs, R.area_eps
    pos = {k: (x, y) for k, x, y in col.centers}

    def disc(k):
        return M.printed_disc(*pos[k], col.radius_at(k), R.droplet, R.stroke, quad_segs=q)
    D1, D0 = disc(k1), disc(k1 - 1)
    if not M.reaches_beyond(D1, D0, R.step, quad_segs=q, area_eps=eps):
        return "pass"
    if M.reaches_beyond(D1, D0, R.flat_factor * R.step, quad_segs=q, area_eps=eps):
        return "fail"
    for j in range(R.window_layers, 1, -1):
        if (k1 - j) in pos and not M.reaches_beyond(D1, disc(k1 - j), j * R.step, quad_segs=q, area_eps=eps):
            return "warn"
    return "fail"


def _column(p, steps, n_below=10, n_above=5, radii=None):
    """A vertical column of `n_below` layers, then the given sideways steps (mm, one a layer), then `n_above` layers
    straight up."""
    cs = [(k, 0.0, 0.0) for k in range(n_below)]
    x = 0.0
    for s in steps:
        x += s
        cs.append((len(cs), x, 0.0))
    for _ in range(n_above):
        cs.append((len(cs), x, 0.0))
    return Column(id="P000", centers=cs, radius_mm=p.arc_r_mm, layer_name="PILLAR_P000", radii=dict(radii or {}))


def _plan(p, *cols, paths=()):
    return BuildPlan(name="SYNTH_one_band", profile=p, columns=list(cols), paths=list(paths), cal_box_mm=None)


# -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
def test_step_under_one_delta_passes(preset):
    p = _prof(preset)
    col = _column(p, [0.9 * _delta(p)])
    assert _angle(_plan(p, col)) == []
    assert _module_verdict(p, col, 10) == "pass"


@pytest.mark.parametrize("preset", PRESETS)
def test_step_of_1_5_delta_on_a_vertical_column_warns(preset):
    p = _prof(preset)
    d = _delta(p)
    col = _column(p, [1.5 * d])
    fl = _angle(_plan(p, col))
    assert [(f.severity, f.k) for f in fl] == [(Severity.WARN, 10)]
    m = fl[0].message
    assert f"juts {1.5 * d * 1000:.2f} µm in one layer; the angle allows {d * 1000:.2f} µm" in m
    assert "a warning, not a FAIL" in m and "over the last 5 layers" in m
    assert _module_verdict(p, col, 10) == "warn"
    assert "ANGLE" not in col.flags                       # the column is not a whole-column FAIL


@pytest.mark.parametrize("preset", PRESETS)
def test_step_of_1_5_delta_without_a_window_fails(preset):
    """A column leaning 1.5 δ every layer from its base: over every run of 2-5 layers the slope is below the angle —
    every step a FAIL, as before this package."""
    p = _prof(preset)
    d = _delta(p)
    col = Column(id="P000", centers=[(k, 1.5 * d * k, 0.0) for k in range(10)], radius_mm=p.arc_r_mm,
                 layer_name="PILLAR_P000")
    fl = _angle(_plan(p, col))
    assert [(f.severity, f.k) for f in fl] == [(Severity.FAIL, k) for k in range(1, 10)]
    assert [_module_verdict(p, col, k) for k in range(1, 10)] == ["fail"] * 9


@pytest.mark.parametrize("preset", PRESETS)
def test_window_the_first_step_of_a_lean(preset):
    """The first step of a lean has the vertical column below it (within the angle over 2 layers): a warning; the
    steps after it have none — each a FAIL.  The same verdicts as the rule module."""
    p = _prof(preset)
    col = _column(p, [1.5 * _delta(p)] * 8)
    sev = {f.k: f.severity for f in _angle(_plan(p, col))}
    mod = {k: _module_verdict(p, col, k) for k in range(10, 18)}
    assert {k: v.value for k, v in sev.items()} == mod


@pytest.mark.parametrize("preset", PRESETS)
def test_step_of_3_1_delta_fails(preset):
    p = _prof(preset)
    col = _column(p, [3.1 * _delta(p)])
    fl = _angle(_plan(p, col))
    assert [(f.severity, f.k) for f in fl] == [(Severity.FAIL, 10)]
    assert fl[0].message.startswith(f"P000: ") and "a warning" not in fl[0].message    # the FAIL text as before
    assert _module_verdict(p, col, 10) == "fail"
    assert "ANGLE" in col.flags


@pytest.mark.parametrize("preset", PRESETS)
def test_a_drop_that_grows_is_judged_by_its_printed_disc(preset):
    """Centre step 1.2 δ (past δ) and the ArcR grows by 2 δ on that layer: the printed disc juts 3.2 δ — a FAIL
    (centres alone would make it a warning)."""
    p = _prof(preset)
    d = _delta(p)
    radii = {k: p.arc_r_mm + 2 * d for k in range(10, 16)}
    col = _column(p, [1.2 * d], radii=radii)
    fl = _angle(_plan(p, col))
    assert [(f.severity, f.k) for f in fl] == [(Severity.FAIL, 10)]
    assert _module_verdict(p, col, 10) == "fail"
    # the same step with the drop growing only 0.5 δ: the disc juts 1.7 δ — a warning
    radii = {k: p.arc_r_mm + 0.5 * d for k in range(10, 16)}
    col = _column(p, [1.2 * d], radii=radii)
    fl = _angle(_plan(p, col))
    assert [(f.severity, f.k) for f in fl] == [(Severity.WARN, 10)]
    assert f"juts {1.7 * d * 1000:.2f} µm" in fl[0].message
    assert _module_verdict(p, col, 10) == "warn"


@pytest.mark.parametrize("preset", PRESETS)
def test_a_drop_that_shrinks_within_the_step_passes(preset):
    """Centre step 1.5 δ while the ArcR shrinks by 1 δ: the printed disc reaches 0.5 δ past the one below — within
    the step, no ANGLE flag (it was an ANGLE FAIL by its centres)."""
    p = _prof(preset)
    d = _delta(p)
    radii = {k: p.arc_r_mm - d for k in range(10, 16)}
    col = _column(p, [1.5 * d], radii=radii)
    assert _angle(_plan(p, col)) == []
    assert _module_verdict(p, col, 10) == "pass"


@pytest.mark.parametrize("preset", PRESETS)
def test_a_drop_that_grows_with_its_centre_within_the_step_is_supports(preset):
    """Centre step 0.5 δ and the ArcR grows 1 δ: ANGLE does not judge it (its centre is within the angle) — a drop
    whose size changes is SUPPORT's, judged against everything printed below (v1.6), as before this package."""
    p = _prof(preset)
    d = _delta(p)
    radii = {k: p.arc_r_mm + d for k in range(10, 16)}
    col = _column(p, [0.5 * d], radii=radii)
    assert _angle(_plan(p, col)) == []


@pytest.mark.parametrize("preset", PRESETS)
def test_one_cause_one_verdict_with_run_all_checks(preset):
    """On a plan, the 1.5 δ step is one ANGLE warning and the layer is WARN, not FAIL."""
    p = _prof(preset)
    col = _column(p, [1.5 * _delta(p)])
    plan = _plan(p, col)
    run_all_checks(plan)
    ang = [f for f in plan.flags if f.code == "ANGLE"]
    assert [(f.severity, f.k) for f in ang] == [(Severity.WARN, 10)]
    assert not [f for f in plan.flags if f.severity == Severity.FAIL and f.k == 10]


def test_a_measured_step_limit_keeps_its_fail():
    """At a preset with a measured per-drop step (300-NMC: 1.155 µm) a step in the band is an ANGLE warning AND the
    measured STEP FAIL (an ANGLE FAIL used to stand for both)."""
    p = ProcessProfile.from_nozzle("300-NMC")
    assert p.max_lean_step_um
    d = _delta(p)
    col = _column(p, [1.5 * d])
    fl = check_columns(_plan(p, col))
    got = sorted((f.code, f.severity.value) for f in fl if f.k == 10)
    assert ("ANGLE", "warn") in got and ("STEP", "fail") in got


# -----------------------------------------------------------------------------------------------
def _two_pillars(p, gap_mm, n=50):
    r = printed_arc_radius_for(p, p.arc_r_mm)
    a = Column(id="A", centers=[(k, 0.0, 0.0) for k in range(n)], radius_mm=p.arc_r_mm, layer_name="PILLAR_A")
    b = Column(id="B", centers=[(k, 2 * r + gap_mm, 0.0) for k in range(n)], radius_mm=p.arc_r_mm,
               layer_name="PILLAR_B")
    return a, b


def _gap_by_shapely(p, a, b, k=0):
    ra = printed_arc_radius_for(p, a.radius_at(k))
    rb = printed_arc_radius_for(p, b.radius_at(k))
    return Point(a.centers[k][1:]).buffer(ra, quad_segs=64).distance(Point(b.centers[k][1:]).buffer(rb, quad_segs=64))


def test_two_pillars_100um_apart_in_a_50_layer_stack():
    """300-LFP: the clearance at 50 layers is 133 µm — a WARN naming it; 300: 60 µm everywhere — nothing."""
    for preset, n_warn in (("300-LFP", 1), ("300", 0)):
        p = _prof(preset)
        a, b = _two_pillars(p, 0.100)
        plan = _plan(p, a, b)
        assert _gap_by_shapely(p, a, b) == pytest.approx(0.100, abs=1e-4)          # independent of the check
        fl = [f for f in check_column_clearance(plan) if f.severity == Severity.WARN]
        assert len(fl) == n_warn
        c_n = p.clearance_at_um(50)
        assert (c_n > 100.0) == (n_warn == 1)
        if n_warn:
            assert fl[0].feature_ids == ("A", "B")
            assert f"edge gap 100 µm < {c_n:.0f} µm (clearance at 50 layers)" in fl[0].message


def test_a_pillar_and_a_wall_100um_apart_the_same():
    """The pillar–path pair gets the same verdict as two pillars (the grown clearance was already its)."""
    for preset, n_warn in (("300-LFP", 1), ("300", 0)):
        p = _prof(preset)
        r = printed_arc_radius_for(p, p.arc_r_mm)
        a = Column(id="A", centers=[(k, 0.0, 0.0) for k in range(50)], radius_mm=p.arc_r_mm, layer_name="PILLAR_A")
        x = r + 0.100 + p.line_width_mm / 2.0                 # the wall's centreline: 100 µm edge to edge
        walls = [PathFeature(k=k, kind="wall",
                             vertices=[(x, -0.3), (x, 0.3)], bulges=[0.0, 0.0], closed=False, layer_name="WALL",
                             id=f"W{k}") for k in range(50)]
        plan = _plan(p, a, paths=walls)
        fl = [f for f in check_path_clearance(plan) if f.severity == Severity.WARN]
        assert len(fl) == n_warn
        a2, b2 = _two_pillars(p, 0.100)
        fl2 = [f for f in check_column_clearance(_plan(p, a2, b2)) if f.severity == Severity.WARN]
        assert len(fl2) == len(fl)


def test_converging_columns_use_the_grown_clearance():
    """Two columns closing in from 300 µm to a 100 µm edge gap over 50 layers: a CONVERGE WARN at 300-LFP (133 µm at
    50 layers), none at 300 (60 µm)."""
    for preset, n_warn in (("300-LFP", 1), ("300", 0)):
        p = _prof(preset)
        r = printed_arc_radius_for(p, p.arc_r_mm)
        n = 50
        a = Column(id="A", centers=[(k, 0.0, 0.0) for k in range(n)], radius_mm=p.arc_r_mm, layer_name="PILLAR_A")
        far, near = 2 * r + 0.300, 2 * r + 0.100
        b = Column(id="B", centers=[(k, far + (near - far) * k / (n - 1), 0.0) for k in range(n)],
                   radius_mm=p.arc_r_mm, layer_name="PILLAR_B")
        fl = [f for f in check_convergence(_plan(p, a, b)) if f.severity == Severity.WARN]
        assert len(fl) == n_warn
        if n_warn:
            assert f"< clearance {p.clearance_at_um(n):.0f} µm (clearance at {n} layers)" in fl[0].message


def test_preset_300_messages_unchanged():
    """At preset 300 (no width table) the clearance text is the plain one, as before the package."""
    p = _prof("300")
    a, b = _two_pillars(p, 0.040, n=5)
    fl = check_column_clearance(_plan(p, a, b))
    assert fl and fl[0].message == "A–B: edge gap 40 µm < 60 µm at k=0 (overspray fuse risk)"
