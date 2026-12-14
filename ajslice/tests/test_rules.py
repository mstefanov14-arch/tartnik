"""Unit tests for the fabrication rules and the emitter core (no geometry libs needed)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
import math

import pytest

from ajslice.model import BandSpec, BuildPlan, Column, ProcessProfile
from ajslice.rules.constraints import (dx_for_angle, lean_angle_deg, overlap_ratio,
                                       run_all_checks, validate_name)
from ajslice.lisp.emit import check_parens, count_entities, emit_lisp


def test_angle_convention():
    assert lean_angle_deg(0, 0, 0.002) == 90.0
    # dx = dz / tan(60°) -> 60° from substrate
    dz = 0.002
    dx = dz / math.tan(math.radians(60))
    assert abs(lean_angle_deg(dx, 0, dz) - 60.0) < 1e-6
    assert abs(dx_for_angle(60, dz) - dx) < 1e-12
    assert dx_for_angle(90, dz) == 0.0


def test_profile_presets_and_overrides():
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=28.0, critical_angle_deg=45)
    assert p.nozzle_um == 300 and p.arc_diameter_um == 28.0 and p.critical_angle_deg == 45
    assert abs(p.arc_r_mm - 0.014) < 1e-12
    assert abs(p.angle_from_dx(p.max_dx_mm()) - 45) < 1e-9


def test_overlap():
    assert overlap_ratio(0.0, 0.03) == 1.0
    assert abs(overlap_ratio(0.005, 0.030) - (25 / 30)) < 1e-12
    assert overlap_ratio(0.05, 0.03) == 0.0


@pytest.mark.parametrize("bad", ["2D_Pad", "has space", "a-b", ""])
def test_bad_names(bad):
    assert validate_name(bad)


def test_good_names():
    for n in ["Pad_2D_4mm_x8", "WavyWall_6mm_x20", "CriticalAngle_Sweep_B1", "VERTICAL_DIAM_ARRAY"]:
        assert validate_name(n) == []


def _plan_with_lean(angle_deg: float, layers: int = 20) -> BuildPlan:
    p = ProcessProfile.from_nozzle(300, layer_height_um=2.0, critical_angle_deg=40)
    dx = dx_for_angle(angle_deg, p.layer_height_mm)
    col = Column(id="P000", centers=[(k, k * dx, 0.0) for k in range(layers)],
                 radius_mm=p.arc_r_mm, layer_name="PILLAR_P000")
    return BuildPlan(name="T", profile=p, columns=[col], cal_box_mm=None)


def test_angle_flags():
    ok = _plan_with_lean(60)
    run_all_checks(ok)
    assert not [f for f in ok.flags if f.code == "ANGLE"]
    bad = _plan_with_lean(30)
    run_all_checks(bad)
    fails = [f for f in bad.flags if f.code == "ANGLE"]
    assert fails and fails[0].severity.value == "fail"
    assert "ANGLE" in bad.columns[0].flags


def test_clearance_flag():
    p = ProcessProfile.from_nozzle(300, clearance_um=120)
    a = Column(id="A", centers=[(0, 0.0, 0.0)], radius_mm=p.arc_r_mm, layer_name="PILLAR_A")
    b = Column(id="B", centers=[(0, 0.05, 0.0)], radius_mm=p.arc_r_mm, layer_name="PILLAR_B")  # 50 µm apart
    plan = BuildPlan(name="T", profile=p, columns=[a, b], cal_box_mm=None)
    run_all_checks(plan)
    assert any(f.code == "CLEARANCE" for f in plan.flags)


def test_emit_band_global_k_and_origin(tmp_path):
    plan = _plan_with_lean(50, layers=100)
    plan.name = "Band_Test"
    b1 = BandSpec(1, 0, 50, 30.0, 0.15, 0.0)
    b2 = BandSpec(2, 50, 100, 27.0, 0.20, 100.0)
    r1 = emit_lisp(plan, tmp_path, name="Band_Test_B1", band=b1)
    r2 = emit_lisp(plan, tmp_path, name="Band_Test_B2", band=b2)
    assert r1.n_arcs == 50 and r2.n_arcs == 50
    assert check_parens(r1.text) == 0 and check_parens(r2.text) == 0
    assert count_entities(r1.text)["Arc"] == 50
    # radius taper applied by band
    assert "(cons 40 0.01500)" in r1.text and "(cons 40 0.01350)" in r2.text
    # B2 first arc X = base + 50*dx (absolute), not 0
    dx = dx_for_angle(50, plan.profile.layer_height_mm)
    assert f"(cons 10 (list {50*dx:.5f} 0.00000 0))" in r2.text
    # header carries the operator instructions
    assert "SCAN SPEED: 0.2 mm/s" in r2.text and "RAISE NOZZLE Z: +100 um" in r2.text
    assert "ORIGIN PRESERVED" in r2.text
    assert "PREDICTED PRG FEATURES: (50 arcs + 0 polylines) x 1 = 50" in r1.text


def test_emit_rejects_bad_name(tmp_path):
    plan = _plan_with_lean(60)
    plan.name = "2bad"
    with pytest.raises(ValueError):
        emit_lisp(plan, tmp_path)


# --------------------------------------------------------------------------- #
# v0.2 rules: CLEARANCE ids, CONVERGE (fact 7), SHUTTER rotation (fact 10),
# band overlap through a droplet taper (fact 6).  Geometry here is built from
# the generators (test fixtures, not data); expected k values are hand-computed.
# --------------------------------------------------------------------------- #
import time

from ajslice.generators import pillar_grid
from ajslice.lisp.bands import make_bands
from ajslice.model import Severity
from ajslice.rules.constraints import (check_band_overlap, check_clearance, check_columns, check_convergence,
                                       check_shutter_gap)


def _prof(**kw) -> ProcessProfile:
    # The hand-computed clearance / CONVERGE cases below were built around a 150 µm clearance; pin it so they keep
    # testing the mechanism. The 60 µm DEFAULT is tested in test_default_clearance_is_60um.
    kw.setdefault("clearance_um", 150.0)
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0, **kw)


def test_default_clearance_is_60um():
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0)
    # 2026-12-13 (1.9): the preset note names the maintainer as the source, not a person
    assert p.clearance_um == 60.0 and 'clearance' in p.preset_notes['clearance_um'].lower()


def _codes(flags, code, sev=None):
    return [f for f in flags if f.code == code and (sev is None or f.severity == sev)]


def test_clearance_keeps_feature_ids():
    p = ProcessProfile.from_nozzle(300, clearance_um=120)
    a = Column(id="A", centers=[(0, 0.0, 0.0), (1, 0.0, 0.0)], radius_mm=p.arc_r_mm, layer_name="PILLAR_A")
    b = Column(id="B", centers=[(0, 0.05, 0.0), (1, 0.05, 0.0)], radius_mm=p.arc_r_mm, layer_name="PILLAR_B")
    plan = BuildPlan(name="T", profile=p, columns=[a, b], cal_box_mm=None)
    fl = check_clearance(plan)
    assert len(fl) == 1                                   # one flag per pair, at the first layer
    f = fl[0]
    assert f.feature_ids == ("A", "B") and f.feature_id == "A" and f.k == 0
    assert f.xy_mm == pytest.approx((0.025, 0.0))
    assert f.message.startswith("A–B:")                   # preview.index_flags parses this prefix


def test_converge_warns_on_collision_course_hand_computed():
    # col0 leans 50° toward a vertical col1 200 µm away: dx = 2/tan50 = 1.6782 µm/layer.
    # edge gap = 200 − 30 − k·1.6782 µm < 150 first at k = 12 (k=11: 151.5, k=12: 149.9).
    # v1.6: the gap is measured edge to edge of what PRINTS — an ArcR 15 drop prints r 27.5 µm
    # (M1) — so the pair stands 225 µm apart for the same 170 µm base gap: 225 − 55 − k·1.6782 < 150 first at k = 12
    p = _prof()
    plan = pillar_grid(p, layers=200, cell_gap_mm=0.225, rows=1, col_angles_deg=[50, 90], name="Conv")
    fl = run_all_checks(plan)
    w = _codes(fl, "CONVERGE", Severity.WARN)
    assert len(w) == 1
    f = w[0]
    assert f.feature_ids == ("C0R0", "C1R0") and f.k == 12
    dx = dx_for_angle(50, 0.002)
    assert f.xy_mm == pytest.approx(((12 * dx + 0.225) / 2, 0.0), abs=1e-9)
    assert "converging" in f.message and "k=12" in f.message
    # CLEARANCE fires at the same first layer; the base was fine
    c = _codes(fl, "CLEARANCE")
    assert len(c) == 1 and c[0].k == 12


def test_converge_ascending_dx_diverges_never_warns():
    # Same pair, ascending dx left→right (the load-bearing design): distance grows → no WARN.
    p = _prof()
    plan = pillar_grid(p, layers=200, cell_gap_mm=0.225, rows=1, col_angles_deg=[90, 50], name="Div")   # v1.6, above
    fl = run_all_checks(plan)
    assert not _codes(fl, "CONVERGE", Severity.WARN)
    assert not _codes(fl, "CLEARANCE")                     # printed base gap 225 − 55 = 170 µm ≥ 150 µm
    info = _codes(fl, "CONVERGE", Severity.INFO)           # 225 µm < 300 µm leaning clearance
    # v1.6: at the old 200 µm spacing the printed base gap is 145 µm < 150 µm — a CLEARANCE WARN
    near = run_all_checks(pillar_grid(p, layers=200, cell_gap_mm=0.2, rows=1, col_angles_deg=[90, 50], name="Div2"))
    assert [f.k for f in _codes(near, "CLEARANCE")] == [0] and "edge gap 145 µm" in _codes(near, "CLEARANCE")[0].message
    assert len(info) == 1 and info[0].feature_ids == ("C0R0", "C1R0") and info[0].k == 0
    assert "not converging" in info[0].message


def test_original_36um_architecture_clearance_at_base_but_no_converge_warn():
    # Reference prompt R4: 36 µm centres, ascending dx → trajectories diverge; worst clearance at the base.
    p = _prof()
    plan = pillar_grid(p, layers=100, cell_gap_mm=0.036, rows=2, col_angles_deg=[90, 80, 70, 60, 50], name="A36")
    fl = run_all_checks(plan)
    assert not _codes(fl, "CONVERGE", Severity.WARN)
    clr = _codes(fl, "CLEARANCE")
    assert clr and all(f.k == 0 for f in clr)              # 36 − 30 = 6 µm gap at the base (fact 7: fused)
    assert all(len(f.feature_ids) == 2 for f in clr)


def test_reference_sweep_at_500um_is_clean():
    p = _prof()
    plan = pillar_grid(p, layers=200, cell_gap_mm=0.5, rows=4, col_angles_deg=[90, 80, 70, 60, 50], name="CS")
    fl = run_all_checks(plan)
    assert not _codes(fl, "CONVERGE") and not _codes(fl, "CLEARANCE") and not _codes(fl, "ANGLE")


def test_converge_starting_in_violation_and_closing_warns_at_base():
    p = _prof()
    plan = pillar_grid(p, layers=100, cell_gap_mm=0.1, rows=1, col_angles_deg=[50, 90], name="C0")
    w = _codes(run_all_checks(plan), "CONVERGE", Severity.WARN)
    assert len(w) == 1 and w[0].k == 0


def test_parallel_and_vertical_pairs_do_not_converge():
    p = _prof()
    par = pillar_grid(p, layers=100, cell_gap_mm=0.1, rows=1, col_angles_deg=[60, 60], name="Par")
    assert not _codes(check_convergence(par), "CONVERGE", Severity.WARN)
    vert = pillar_grid(p, layers=50, cell_gap_mm=0.1, rows=1, col_angles_deg=[90, 90], name="Ver")
    fl = run_all_checks(vert)
    assert not _codes(fl, "CONVERGE")                       # vertical: no WARN, no INFO
    assert _codes(fl, "CLEARANCE")                          # static spacing is CLEARANCE's job


def test_converge_info_is_capped_but_counted():
    from ajslice.rules import constraints as C
    p = _prof()
    plan = pillar_grid(p, layers=20, cell_gap_mm=0.25, rows=12, col_angles_deg=[90, 80] * 6, name="Many")
    fl = check_convergence(plan)
    info = _codes(fl, "CONVERGE", Severity.INFO)
    assert len(info) == C.MAX_PAIR_INFO + 1
    assert info[-1].feature_ids == () and "leaning-column pairs" in info[-1].message
    n_total = int(info[-1].message.split()[0])
    assert n_total > C.MAX_PAIR_INFO


def test_pairwise_rules_fast_on_400_columns(monkeypatch, record_property):
    # 20 × 20 grid of alternating-lean columns, 60 layers (24,000 centres): spatial hash + sort-and-sweep.
    # (changed 2026-11-14): "took < 5 s" became the work the sweep does — CONVERGE
    # measures exactly the column pairs whose reach boxes overlap (x, y and layers; counted here by brute force on
    # the same boxes), not all 79,800 pairs; the seconds are reported (record_property), not asserted.  The
    # CLEARANCE spatial hash counts nothing it returns, so its share is not counted here.
    from ajslice.rules import constraints as C
    p = _prof()
    plan = pillar_grid(p, layers=60, cell_gap_mm=0.2, rows=20, col_angles_deg=[90, 50] * 10, name="Big")
    seen = []
    real = C._candidate_pairs

    def counting(tracks, margin):
        out = real(tracks, margin)
        seen.append((tracks, margin, out))
        return out

    monkeypatch.setattr(C, "_candidate_pairs", counting)
    t = time.perf_counter()
    fl = check_clearance(plan) + check_convergence(plan)
    record_property("pairwise_rules_s", round(time.perf_counter() - t, 3))
    assert _codes(fl, "CONVERGE", Severity.WARN)            # [50, 90] neighbours approach each other
    (tracks, margin, pairs), = seen
    n = len(tracks)
    assert n == 400
    want = [(i, j) for i in range(n) for j in range(i + 1, n)
            if tracks[i].bbox[0] - margin[i] <= tracks[j].bbox[1] + margin[j]
            and tracks[j].bbox[0] - margin[j] <= tracks[i].bbox[1] + margin[i]
            and not (tracks[i].bbox[2] - margin[i] > tracks[j].bbox[3] + margin[j]
                     or tracks[j].bbox[2] - margin[j] > tracks[i].bbox[3] + margin[i])
            and not (tracks[i].ks[0] > tracks[j].ks[-1] or tracks[j].ks[0] > tracks[i].ks[-1])]
    assert pairs == want and len(pairs) < n * (n - 1) // 2


def test_shutter_rotation_rule():
    p = _prof()
    p.arc_rotation_deg = 45.0
    plan = BuildPlan(name="T", profile=p, cal_box_mm=None)
    f = check_shutter_gap(plan)
    assert len(f) == 1 and f[0].code == "SHUTTER" and "90" in f[0].message
    assert check_shutter_gap(BuildPlan(name="T", profile=_prof(), cal_box_mm=None)) == []


def test_angle_message_names_the_layer_height_estimate():
    bad = _plan_with_lean(30)
    run_all_checks(bad)
    f = _codes(bad.flags, "ANGLE")[0]
    assert "layer-height estimate" in f.message and "[ASSUMED]" in f.message


def test_band_overlap_through_taper():
    # Fact 6: constant dx through a 30/27/24/21 µm taper keeps the overlap high.
    p = _prof()
    plan = pillar_grid(p, layers=200, cell_gap_mm=0.5, rows=1, col_angles_deg=[90, 50], name="Tap")
    bands = make_bands(plan, n_bands=4, droplets_um=[30, 27, 24, 21])
    assert check_band_overlap(plan, bands) == []
    worst = overlap_ratio(dx_for_angle(50, 0.002), 0.021)   # (ours) linear overlap at 21 µm, 50°
    assert worst == pytest.approx((21 - 1.6782) / 21, abs=1e-4) and worst >= 0.76
    # an absurd taper (3 µm in band 2) drops below 50 % → one WARN for the leaning column only
    bad = make_bands(plan, n_bands=2, droplets_um=[30, 3])
    fl = check_band_overlap(plan, bad)
    assert len(fl) == 1 and fl[0].code == "OVERLAP" and fl[0].feature_id == "C1R0" and "band 2" in fl[0].message
    assert fl[0].k == 100


def test_band_overlap_never_double_reports_check_columns():
    # 20 µm/layer drift: overlap at the full 30 µm is already < 50 % → check_columns' OVERLAP; an untapered
    # band split must not repeat it, and a taper only reports steps the taper itself pushed below 50 %.
    p = _prof()
    col = Column(id="W", centers=[(k, k * 0.020, 0.0) for k in range(40)], radius_mm=p.arc_r_mm, layer_name="PILLAR_W")
    plan = BuildPlan(name="T", profile=p, columns=[col], cal_box_mm=None)
    assert _codes(check_columns(plan), "OVERLAP")
    assert check_band_overlap(plan, make_bands(plan, n_bands=2)) == []
    assert check_band_overlap(plan, make_bands(plan, n_bands=2, droplets_um=[30, 24])) == []


# --------------------------------------------------------------------------- #
# v0.2 fix round (2026-10-23, after the blind test): B1 exact-critical lean passes,
# B4 CLEARANCE beyond pillars.  PathFeatures here are hand-built test fixtures (mm),
# ids in the slicer's "<kind><k>_<i>" convention; expected gaps are hand-computed.
# --------------------------------------------------------------------------- #
from ajslice.model import PathFeature, SliceLayer
from ajslice.rules import constraints as C


def test_column_at_exactly_critical_passes_parametric():
    # Blind check 3: the group's 90…50° sweep at crit 50 → the 50° column is AT the limit, not below.
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=50.0)
    plan = pillar_grid(p, layers=200, cell_gap_mm=0.5, rows=1, col_angles_deg=[90, 80, 70, 60, 50], name="Eq")
    assert not _codes(run_all_checks(plan), "ANGLE")
    assert "ANGLE" not in plan.columns[-1].flags
    low = pillar_grid(p, layers=20, cell_gap_mm=0.5, rows=1, col_angles_deg=[49.9], name="Lo")
    assert len(_codes(run_all_checks(low), "ANGLE", Severity.FAIL)) == 19       # 0.1° below → every step


def test_step_noise_at_critical_passes_but_real_excess_fails():
    # Sliced centroids carry ~1e-8 mm noise (blind check 3: top layer of a strut at exactly 40° read 39.9998°).
    p = _prof()
    dz = 0.002
    lim = dx_for_angle(40.0, dz)
    assert not C.step_below_critical(p, lim + 2e-8, 0.0, dz)          # noise → PASS
    assert C.step_below_critical(p, lim + 1e-6, 0.0, dz)              # 1 nm too far → FAIL (39.99°)
    assert not C.step_below_critical(p, lim, 0.0, dz)
    col = Column(id="N", centers=[(k, k * lim + (2e-8 if k == 9 else 0.0), 0.0) for k in range(10)],
                 radius_mm=p.arc_r_mm, layer_name="PILLAR_N")
    plan = BuildPlan(name="T", profile=p, columns=[col], cal_box_mm=None)
    assert not _codes(check_columns(plan), "ANGLE") and "ANGLE" not in col.flags


def test_overlap_exactly_at_minimum_passes():
    p = _prof()
    half = 0.015                                                       # step = droplet/2 → overlap 50 % exactly
    col = Column(id="H", centers=[(k, k * half, 0.0) for k in range(5)], radius_mm=p.arc_r_mm, layer_name="PILLAR_H")
    plan = BuildPlan(name="T", profile=p, columns=[col], cal_box_mm=None)
    assert not _codes(check_columns(plan), "OVERLAP")
    col.centers = [(k, k * (half + 1e-6), 0.0) for k in range(5)]
    assert len(_codes(check_columns(plan), "OVERLAP")) == 4


def _wall(k: int, i: int, y: float, x0: float = -0.5, x1: float = 0.5, kind="wall", pid=None) -> PathFeature:
    return PathFeature(k=k, kind=kind, vertices=[(x0, y), (x1, y)], bulges=[0.0, 0.0], closed=False,
                       layer_name="PATH", id=pid or f"W{k}_{i}_0")


def _sliced(p, paths, columns=(), n_layers=10):
    plan = BuildPlan(name="T", profile=p, paths=list(paths), columns=list(columns), cal_box_mm=None)
    plan.layers = [SliceLayer(k=k, z_mm=(k + 0.5) * 0.002) for k in range(n_layers)]
    return plan


def test_path_path_clearance_one_warn_per_pair_with_ids():
    # Two wall centrelines 46 µm apart on 10 layers: bead edge gap 46 − 55 = −9 µm < 150 µm → ONE WARN (v0.4: the
    # bead is the printed LINE width, 55 µm for the 30 µm droplet; v0.2–v0.3: 46 − 30 = 16 µm).
    p = _prof()
    plan = _sliced(p, [w for k in range(10) for w in (_wall(k, 0, -0.023), _wall(k, 1, 0.023))])
    fl = _codes(check_clearance(plan), "CLEARANCE")
    assert len(fl) == 1
    f = fl[0]
    # v1.5 (B1 fix, 2026-11-09): a plan with no design (no sections, no slice polygons) cannot say the model joins
    # them, so overlapping beads (−9 µm) stay a WARN, as in 1.4
    assert f.severity == Severity.WARN and f.k == 0 and f.feature_ids == ("W0_0_0", "W0_1_0")
    assert "edge gap -9 µm" in f.message and C.BY_DESIGN_TEXT not in f.message
    # … with a design that holds the space between them (one bar), the overlap is "touching by design", INFO
    plan = _sliced(p, [w for k in range(10) for w in (_wall(k, 0, -0.023), _wall(k, 1, 0.023))])
    from shapely.geometry import box                       # (only this check needs a geometry lib)
    plan.design = {k: box(-0.5, -0.05, 0.5, 0.05) for k in range(10)}
    fl = _codes(check_clearance(plan), "CLEARANCE")
    assert len(fl) == 1
    f = fl[0]
    assert f.severity == Severity.INFO and f.k == 0 and f.feature_ids == ("W0_0_0", "W0_1_0")
    assert C.BY_DESIGN_TEXT in f.message and "edge gap -9 µm" in f.message and "overlap" in f.message
    # v1.5 (B1, 2026-11-09): the WARN format, on walls 100 µm apart (edge gap 100 − 55 = 45 µm, beads apart)
    plan = _sliced(p, [w for k in range(10) for w in (_wall(k, 0, -0.05), _wall(k, 1, 0.05))])
    fl = _codes(check_clearance(plan), "CLEARANCE")
    assert len(fl) == 1
    f = fl[0]
    assert f.severity == Severity.WARN and f.k == 0 and f.feature_ids == ("W0_0_0", "W0_1_0")
    assert "edge gap 45 µm" in f.message and "on 10 layer(s) k=0–9" in f.message and "(ours)" in f.message
    assert "bead = line width 55 µm" in f.message
    assert f.xy_mm[1] == pytest.approx(0.0, abs=1e-9)
    # 220 µm apart → gap 220 − 55 = 165 µm ≥ 150 µm → nothing (200 µm apart would now be 145 µm: flagged)
    far = _sliced(p, [w for k in range(3) for w in (_wall(k, 0, -0.11), _wall(k, 1, 0.11))], n_layers=3)
    assert not _codes(check_clearance(far), "CLEARANCE")


def test_pillar_path_clearance():
    # Ø60 pillar (ArcR 30 µm, printed 2R) centred 72.5 µm from a wall centreline: 72.5 − 30 − 27.5
    # (half the 55 µm line) = 15 µm (v0.2–v0.3: 70 − 30 − 15 = 25 µm with a droplet-wide bead).
    # v1.6: gaps are measured edge to edge of what PRINTS; under D1 / M1 a Ø60 pillar's Arc is
    # ArcR 17.5 µm and prints r 30 µm (`arc_radius_for_printed`) — the same 15 µm gap (an ArcR 30 Arc would print r 42.5)
    from ajslice.model import arc_radius_for_printed
    p = _prof()
    col = Column(id="P000", centers=[(k, 0.0, 0.0725) for k in range(5)], radius_mm=arc_radius_for_printed(p, 0.03),
                 layer_name="PILLAR_P000")
    plan = _sliced(p, [_wall(k, 0, 0.0) for k in range(5)], [col], n_layers=5)
    fl = _codes(check_clearance(plan), "CLEARANCE")
    assert len(fl) == 1 and fl[0].feature_ids == ("P000", "W0_0_0") and "edge gap 15 µm" in fl[0].message
    assert "path–pillar" in fl[0].message


def test_a_feature_never_conflicts_with_itself():
    # Outline + raster stripes + a hole outline of ONE slice polygon (O/F/H k_i ids), and the chained rings of
    # one thick wall (W k_i_c j), are one feature each: no CLEARANCE however close their beads are.
    p = _prof()
    ring = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
    hole = [(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)]
    paths = [PathFeature(0, "outline", ring, [0.0] * 4, True, "OUTLINE", "O0_0"),
             PathFeature(0, "outline", hole, [0.0] * 4, True, "OUTLINE", "H0_0_0"),
             _wall(0, 0, 0.0, -0.18, 0.18, kind="fill", pid="F0_0_0"),
             _wall(0, 0, 0.015, -0.18, 0.18, kind="fill", pid="F0_0_1"),
             _wall(0, 1, 0.5, pid="W0_1_c0"), _wall(0, 1, 0.515, pid="W0_1_c1")]
    assert not _codes(check_clearance(_sliced(p, paths, n_layers=1)), "CLEARANCE")
    # …but a second polygon outside the outline is a distinct feature
    paths.append(_wall(0, 2, 0.275, pid="W0_2_0"))                    # 75 µm from the outline: 75 − 55 = 20 µm
    fl = _codes(check_clearance(_sliced(p, paths, n_layers=1)), "CLEARANCE")
    assert [f.feature_ids for f in fl] == [("O0_0", "W0_2_0")] and "edge gap 20 µm" in fl[0].message


def test_parametric_structures_are_one_feature_per_layer():
    # Generators (no slice layers): the pad's outline + spiral, the wavy wall's outline + rows are ONE designed
    # structure → no path CLEARANCE ([ASSUMED] (ours); the 4 mm wavy rows are 45–72 µm apart edge to edge).
    from ajslice.generators import pad_2d, wavy_wall
    p = _prof()
    assert not _codes(run_all_checks(pad_2d(4, 8, p)), "CLEARANCE")
    assert not _codes(run_all_checks(wavy_wall(4, 20, p)), "CLEARANCE")


def test_bulge_points_semicircle():
    pts = C.bulge_points([(0.0, 0.0), (0.1, 0.0)], [1.0, 0.0], closed=False)
    assert pts[0] == (0.0, 0.0) and pts[-1] == (0.1, 0.0) and len(pts) == 19     # 180° / 10° chords
    r = [math.hypot(x - 0.05, y) for x, y in pts]
    assert max(r) == pytest.approx(0.05) and min(r) == pytest.approx(0.05)
    assert min(y for _, y in pts) == pytest.approx(-0.05)                       # +1 = CCW: bulges right of travel
    assert C.bulge_points([(0, 0), (1, 0)], [0.0, 0.0], closed=False) == [(0.0, 0.0), (1.0, 0.0)]


def test_path_clearance_capped_and_fast():
    # 120 layers × 30 parallel walls 110 µm apart (55 µm line: neighbour gap 55 µm, next-but-one 165 µm ≥ 150 µm):
    # 29 pairs, each ONE run over all layers; then 150 separate one-layer conflicts → capped at
    # MAX_PATH_CLEARANCE_FLAGS + 1.  (v0.2–v0.3, droplet bead: 100 µm apart gave the same 29 pairs.)
    # (changed 2026-11-14): "took < 5 s" became the work done — the exact distance
    # is measured only for the pairs within reach (clearance + one line width: the 29 neighbours 110 µm apart on each
    # of the 120 layers, not the next-but-one 220 µm apart), never all 435 pairs a layer; seconds are reported
    import shapely
    p = _prof()
    plan = _sliced(p, [_wall(k, i, i * 0.11) for k in range(120) for i in range(30)], n_layers=120)
    reach = C.path_clearance_mm(plan) + p.line_width_mm      # the STRtree query's box growth (clearance + 2 half-lines)
    assert 0.11 <= reach < 0.22
    measured = []
    real = shapely.distance

    def counting(a, b, *args, **kw):
        measured.append(len(a))
        return real(a, b, *args, **kw)

    mp = pytest.MonkeyPatch()
    mp.setattr(shapely, "distance", counting)
    try:
        t = time.perf_counter()
        fl = _codes(check_clearance(plan), "CLEARANCE")
        dt = time.perf_counter() - t
    finally:
        mp.undo()
    assert len(fl) == 29 and all("on 120 layer(s)" in f.message for f in fl)
    assert measured == [29] * 120, measured[:5]
    print(f"path clearance took {dt:.2f} s (reported, not asserted)")
    # v1.5 (B1, 2026-11-09): 70 µm apart (edge gap 15 µm, beads apart) — at 40 µm the beads overlap: by design
    many = _sliced(p, [w for k in range(300) for w in (_wall(k, 0, 0.0), _wall(k, 1, 0.07))
                       if k % 2 == 0], n_layers=300)
    fl = _codes(check_clearance(many), "CLEARANCE")
    assert len(fl) == C.MAX_PATH_CLEARANCE_FLAGS + 1 and fl[-1].feature_ids == ()
    assert fl[-1].message.startswith("150 pillar–path / path–path clearance conflicts")
    # … and the by-design INFO lines are capped the same way
    touch = _sliced(p, [w for k in range(300) for w in (_wall(k, 0, 0.0), _wall(k, 1, 0.04))
                        if k % 2 == 0], n_layers=300)
    from shapely.geometry import box
    touch.design = {k: box(-0.5, -0.03, 0.5, 0.07) for k in range(300)}   # (B1 fix: the model joins them)
    fl = _codes(check_clearance(touch), "CLEARANCE")
    assert len(fl) == C.MAX_PATH_CLEARANCE_FLAGS + 1 and all(f.severity == Severity.INFO for f in fl)
    assert fl[-1].feature_ids == () and C.BY_DESIGN_TEXT in fl[-1].message
