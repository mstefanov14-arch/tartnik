"""v1.6: the overhang check measures what prints (2026-11-10).

* The three sections of the SUPPORT check — layer k, layer k−1 and the triangle's base — are the same kind: the
  design polygons ∪ the PRINTED disc of each drop (`model.printed_arc_radius_for`).  A pillar head whose drop prints
  wider than the drop below by ≥ FLAT_STEP_ALLOWED steps FAILs (the nails of F1); one that widens over a few layers
  faster than the angle FAILs (the 20° tee).
* A drop is exempt only where it repeats its column's drop below (ArcR and centre); a leaning drop is checked.
* D5: a one-layer jut past one step and under FLAT_STEP_ALLOWED steps is a WARN that names it; a staircase steeper than
  critical on average does not FAIL (the triangle may be any run of 2 … ANGLE_WINDOW_LAYERS layers, F7).

Every case runs at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3) and is written so it
holds for any Arc radius the classifier picks (changes it under D1).  Geometry: discs and section stacks built
here and the SYNTHETIC fixtures `fixtures/synthetic_v160/SYNTH_v160_nail*` / `_tee` (ours); no third-party model.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import pickle
import re
from pathlib import Path

import pytest
import shapely
import trimesh
from shapely.geometry import Point, box

from ajslice.model import BuildPlan, Column, ProcessProfile, Severity, SliceLayer, printed_arc_radius_for
from ajslice.optimize.contracts import SectionStack
from ajslice.pipeline import slice_sections
from ajslice.slicer import support as SUP

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v160"
PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _step_mm(p: ProcessProfile) -> float:
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _disc(r_mm: float, x: float = 0.0, y: float = 0.0):
    return Point(x, y).buffer(r_mm, quad_segs=64)


def _stack(secs, p: ProcessProfile, name: str = "Body") -> SectionStack:
    dz = p.layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=name)


def _sup(flags, sev=None, k=None):
    return [f for f in flags if f.code == "SUPPORT" and (sev is None or f.severity.value == sev)
            and (k is None or f.k == k)]


def _arc_r_today(p: ProcessProfile, w_mm: float) -> float:
    """The 1.5 classifier's Arc radius: W / 2 clamped to [droplet / 2, 3 droplet / 2]."""
    d = p.droplet_mm
    return min(max(w_mm / 2.0, d / 2.0), 1.5 * d)


def _arc_r_d1(p: ProcessProfile, w_mm: float) -> float:
    """D1 (the brief): ArcR = droplet / 2 + (W − line) / 2, within the same clamp (one line wide or less: d / 2)."""
    d = p.droplet_mm
    return min(max(d / 2.0 + (w_mm - p.arc_stroke_mm) / 2.0, d / 2.0), 1.5 * d)


def _nail_plan(p: ProcessProfile, w_stem_um: float, w_head_um: float, arc_r, n0: int = 20, n1: int = 12):
    """A hand-built nail: design discs (the sliced sections) and one drop column each for the stem and the head, with
    the Arc radius `arc_r(profile, W)` — any rule the classifier might use."""
    dz = p.layer_height_mm
    rs, rh = w_stem_um / 2000.0, w_head_um / 2000.0
    layers = [SliceLayer(k=k, z_mm=(k + 0.5) * dz, polygons=[_disc(rs if k < n0 else rh)]) for k in range(n0 + n1)]
    cols = [Column("P000", [(k, 0.0, 0.0) for k in range(n0)], radius_mm=arc_r(p, 2 * rs)),
            Column("P001", [(k, 0.0, 0.0) for k in range(n0, n0 + n1)], radius_mm=arc_r(p, 2 * rh))]
    return BuildPlan("nail", p, layers=layers, columns=cols), n0


def _printed_reach(p: ProcessProfile, w_um: float, arc_r_mm: float) -> float:
    """How far what layer k counts reaches from the axis: its design disc or its drop's printed disc."""
    return max(w_um / 2000.0, printed_arc_radius_for(p, arc_r_mm))


# --------------------------------------------------------------------------- #
# F1 — a pillar that widens too fast
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
@pytest.mark.parametrize("rule", ["today", "D1"])
@pytest.mark.parametrize("w_stem, w_head", [(30.0, 60.0), (60.0, 90.0)])
def test_a_nail_head_is_judged_on_its_printed_disc(pre, rule, w_stem, w_head):
    """The verdict follows the printed jut at the head's first layer, whichever Arc radius the classifier picks:
    ≥ FLAT_STEP_ALLOWED steps → FAIL (flat), past one step → WARN naming the jut (D5), else nothing.  The 60 → 90 µm
    nail FAILs under both radius rules; the 30 → 60 µm one FAILs with 1.5's radius (its head prints 15 µm wider than
    the stem's drop; 1.5.0 said nothing through `slice_sections`)."""
    p = _prof(pre)
    arc_r = _arc_r_today if rule == "today" else _arc_r_d1
    plan, k_head = _nail_plan(p, w_stem, w_head, arc_r)
    rep = SUP.check_support(plan)
    L = _step_mm(p)
    jut = (_printed_reach(p, w_head, arc_r(p, w_head / 1000.0))
           - _printed_reach(p, w_stem, arc_r(p, w_stem / 1000.0)))
    assert {f.k for f in rep.flags} <= {k_head}
    at = _sup(rep.flags, k=k_head)
    # (the discs are 64-gons: a measured jut is up to 0.12 % of the radius larger than the round one — ours)
    if jut >= SUP.FLAT_STEP_ALLOWED * L * (1 + 1e-6):
        assert [f.severity for f in at] == [Severity.FAIL] and rep.layers[k_head].spot_kind == ["flat"]
        assert rep.layers[k_head].spots[0].protrusion_um == pytest.approx(jut * 1000.0, abs=0.1)
    elif jut > L * 1.02:
        assert [f.severity for f in at] == [Severity.WARN] and rep.layers[k_head].spot_kind == ["jut"]
        m = re.search(r"juts ([0-9.]+) µm in one layer; the angle allows ([0-9.]+) µm", at[0].message)
        assert m and float(m.group(1)) == pytest.approx(jut * 1000.0, abs=0.1)
        assert float(m.group(2)) == pytest.approx(L * 1000.0, abs=0.005)
    elif jut < L * 0.98:
        assert not at
    if w_head - w_stem == 30.0 and (rule == "today" or w_stem >= 60.0):
        assert [f.severity for f in at] == [Severity.FAIL]


def _support_layers(res, sev):
    return sorted({f.k for f in _sup(res.plan.flags, sev)})


def _reach_by_layer(res) -> dict:
    """k → how far layer k's section ∪ printed drop discs reaches from the axis (the fixtures are centred)."""
    p = res.plan.profile
    out = {}
    for lay in res.plan.layers:
        g = shapely.union_all(lay.polygons) if lay.polygons else None
        r = 0.0 if g is None or g.is_empty else max(abs(v) for v in g.bounds)
        for c in res.plan.columns:
            xy = c.center_at(lay.k)
            if xy is not None:
                r = max(r, math.hypot(*xy) + printed_arc_radius_for(p, c.radius_mm))
        out[lay.k] = r
    return out


@pytest.mark.parametrize("pre", PRESETS)
@pytest.mark.parametrize("model", ["nail30_60", "nail60_90", "tee"])
def test_nails_and_the_tee_through_the_optimizers_judge(pre, model):
    """`slice_sections` (how every optimizer candidate is judged) on the review's nails and 20° tee: every layer whose
    printed outline grows past one step in one layer has a SUPPORT flag, a FAIL from FLAT_STEP_ALLOWED steps.  The
    60 → 90 µm nail and the tee FAIL whatever Arc radius the classifier picks; 1.5.0 gave all three 0 FAIL, 0 WARN."""
    from ajslice.optimize.stack import stack_from_mesh
    p = _prof(pre)
    mesh = trimesh.load(FIX / f"SYNTH_v160_{model}.stl", force="mesh")
    st = stack_from_mesh(mesh, p, target_height_mm=float(mesh.extents[2]))
    res = slice_sections(st, p, name=model)
    assert res.plan.columns, "the stems print as drop columns"
    L = _step_mm(p)
    reach = _reach_by_layer(res)
    flagged = {f.k for f in _sup(res.plan.flags)}
    failed = set(_support_layers(res, "fail"))
    for k in sorted(reach):
        if k - 1 not in reach or k == 0:
            continue
        grow = reach[k] - reach[k - 1]          # (2 % margin: facets of the sliced sections, ours)
        if grow > L * 1.02:
            assert k in flagged, (k, grow * 1000)
        if grow >= SUP.FLAT_STEP_ALLOWED * L * 1.02:
            assert k in failed, (k, grow * 1000)
    if model in ("nail60_90", "tee"):
        assert failed, [f.message for f in _sup(res.plan.flags)][:3]


# --------------------------------------------------------------------------- #
# D5 — one flat ledge; F7 — staircases
# --------------------------------------------------------------------------- #
def _stairs(p: ProcessProfile, step_mm: float, every: int, n_steps: int, r0_mm: float = 0.1, base: int = 10):
    secs, r = [], r0_mm
    for i, n in enumerate([base] + [every] * n_steps):
        secs += [_disc(r)] * n
        r += step_mm
    return _stack(secs, p, name="Stairs")


def test_one_flat_ledge_of_7_0_um_warns_and_7_2_um_fails_at_preset_300():
    """Review F7 / D5 at preset 300 (allowed 2.38 µm, flat limit 7.15 µm): 1.5.0 said nothing on a 7.0 µm ledge."""
    p = _prof("300")
    a = slice_sections(_stairs(p, 0.0070, 10, 1), p, name="Ledge")
    assert _support_layers(a, "fail") == [] and _support_layers(a, "warn") == [10]
    msg = _sup(a.plan.flags, "warn")[0].message
    assert "juts 7.00 µm in one layer; the angle allows 2.38 µm" in msg and a.support.layers[10].spot_kind == ["jut"]
    b = slice_sections(_stairs(p, 0.0072, 10, 1), p, name="Ledge")
    assert _support_layers(b, "fail") == [10] and b.support.layers[10].spot_kind == ["flat"]


@pytest.mark.parametrize("pre", PRESETS)
def test_a_ledge_under_the_flat_limit_warns_over_it_fails_under_one_step_passes(pre):
    p = _prof(pre)
    L = _step_mm(p)
    for share, want in ((0.9 / SUP.FLAT_STEP_ALLOWED, None), (0.98, "warn"), (1.02, "fail")):
        res = slice_sections(_stairs(p, share * SUP.FLAT_STEP_ALLOWED * L, 10, 1), p, name="Ledge")
        got = {f.severity.value for f in _sup(res.plan.flags)}
        if want is None:
            assert not got
        else:
            assert got == {want} and {f.k for f in _sup(res.plan.flags)} == {10}


@pytest.mark.parametrize("step_um, every", [(7.0, 4), (4.0, 2), (7.0, 3)])
def test_staircases_steeper_than_critical_on_average_do_not_fail_at_preset_300(step_um, every):
    """Review F7: 7.0 µm every 4 layers (48.8°), 4.0 µm every 2 (45.0°) and 7.0 µm every 3 (40.6°) are steeper than
    40° on average — 1.5.0 FAILed them (7, 10 and 7 flags; a fixed 5-layer window counts ceil(5 / p) risers).
    Expected WARN: yes — by D5 every riser (7.0 or 4.0 µm, between one step and 3 steps in one layer) is a WARN that
    names its jut, even inside a staircase that is steep enough on average."""
    p = _prof("300")
    n = 8 if every > 2 else 12
    res = slice_sections(_stairs(p, step_um / 1000.0, every, n), p, name="Stairs")
    risers = [10 + i * every for i in range(n)]
    assert _support_layers(res, "fail") == []
    assert _support_layers(res, "warn") == risers
    assert all(res.support.layers[k].spot_kind == ["jut"] for k in risers)


@pytest.mark.parametrize("pre", PRESETS)
def test_staircases_pass_or_fail_on_their_average_slope_at_every_preset(pre):
    """Steep enough on average → no FAIL, each riser a WARN (D5); a staircase below critical on average FAILs."""
    p = _prof(pre)
    L = _step_mm(p)
    for s, every, fails in ((0.98 * SUP.FLAT_STEP_ALLOWED * L, 4, False), (1.5 * L, 2, False), (2.5 * L, 2, True)):
        res = slice_sections(_stairs(p, s, every, 8), p, name="Stairs")
        if fails:
            assert _support_layers(res, "fail")
        else:
            assert _support_layers(res, "fail") == []
            assert _support_layers(res, "warn") == [10 + i * every for i in range(8)]


def _check_smooth_slope(pre, n_slope, slicer):
    p = _prof(pre)
    dz = p.layer_height_mm
    for d_deg, fails in ((+1.0, False), (+0.2, False), (-1.0, True)):
        step = dz / math.tan(math.radians(p.critical_angle_deg + d_deg))
        res = slicer(_stack([_disc(0.1)] * 5 + [_disc(0.1 + i * step) for i in range(1, n_slope + 1)], p), p)
        assert res.plan.n_layers == 5 + n_slope
        if fails:
            assert _support_layers(res, "fail")
        else:
            assert not _sup(res.plan.flags), [f.message for f in _sup(res.plan.flags)][:2]


# (changed 2026-11-14): the slope is 20 layers (5 vertical + 15 sloped; same
# angles and layer height) instead of 35 (5 + 30), sliced through the test cache; the 1.6.0 body at 35 layers is the
# `nightly` twin `..._full_height`.
@pytest.mark.parametrize("pre", PRESETS)
def test_a_smooth_slope_just_steeper_than_critical_gets_no_flag(pre):
    """No new WARN on a slope within the angle; one just below it FAILs once its triangle is below critical."""
    from ajslice.tests.cachekit import cached_slice
    _check_smooth_slope(pre, 15, cached_slice)


@pytest.mark.nightly
@pytest.mark.parametrize("pre", PRESETS)
def test_a_smooth_slope_just_steeper_than_critical_gets_no_flag_full_height(pre):
    """The 1.6.0 test at 35 layers (the nightly twin)."""
    _check_smooth_slope(pre, 30, slice_sections)


# --------------------------------------------------------------------------- #
# which drops count
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_only_a_drop_that_repeats_the_one_below_is_exempt(pre):
    """A vertical column: only its first drop is checked.  A column leaning steeper than critical: checked, nothing
    sticks out.  One leaning below critical: its printed discs step out past the allowed step — SUPPORT names it
    (it used to be left to ANGLE alone)."""
    p = _prof(pre)
    dz = p.layer_height_mm
    layers = [SliceLayer(k=k, z_mm=(k + 0.5) * dz) for k in range(12)]

    def col(cid, x0, ang):
        dx = 0.0 if ang >= 90 else dz / math.tan(math.radians(ang))
        return Column(cid, [(k, x0 + k * dx, 0.0) for k in range(12)], radius_mm=p.droplet_mm / 2.0)
    vertical = SUP.check_support(BuildPlan("v", p, layers=layers, columns=[col("V", 0.0, 90.0)]))
    assert vertical.n_checked == 0 and not vertical.flags          # layer 0 is on the substrate; the rest repeat it
    steep = SUP.check_support(BuildPlan("s", p, layers=layers, columns=[col("S", 0.0, p.critical_angle_deg + 1.0)]))
    assert steep.n_checked == 11 and not steep.flags
    # 2026-11-11 (fix 3, one cause one verdict): a lean below critical FAILs ANGLE on every step, so SUPPORT does
    # not repeat it (was: `low.n_fail >= 1 and {f.feature_id for f in low.flags} == {"Lo"}`); the column still FAILs —
    # as ANGLE.  A moving drop whose step ANGLE passes stays SUPPORT's (test_v16_wpA4)
    plan_low = BuildPlan("l", p, layers=layers, columns=[col("Lo", 0.0, p.critical_angle_deg - 10.0)])
    low = SUP.check_support(plan_low)
    assert low.n_checked == 0 and not low.flags
    from ajslice.rules.constraints import check_columns
    assert {(f.code, f.feature_id) for f in check_columns(plan_low) if f.severity == Severity.FAIL} == {("ANGLE", "Lo")}
    assert sum(1 for f in check_columns(plan_low) if f.code == "ANGLE") == 11


@pytest.mark.parametrize("pre", PRESETS)
def test_a_straight_pillar_on_a_pad_gets_no_flag(pre):
    p = _prof(pre)
    for dia_um in (40.0, 80.0, 110.0):
        res = slice_sections(_stack([box(-0.15, -0.15, 0.15, 0.15)] * 10 + [_disc(dia_um / 2000.0)] * 30, p), p)
        assert res.plan.columns and not _sup(res.plan.flags), [f.message for f in _sup(res.plan.flags)][:2]


# --------------------------------------------------------------------------- #
# the text and the worker hand-off
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_the_rule_is_one_plain_sentence(pre):
    p = _prof(pre)
    t = SUP._rule_text(p)
    assert t.endswith(".") and t.count(". ") == 0 and "ArcR" not in t and "k-1" not in t
    assert f"tan {p.critical_angle_deg:g}°" in t and "warning" in t and "FAIL" in t and "[ASSUMED" in t


def test_the_assumed_limits_are_in_the_registry():
    from ajslice.assumptions import find
    for name, value in (("FLAT_STEP_ALLOWED", SUP.FLAT_STEP_ALLOWED), ("ANGLE_WINDOW_LAYERS", SUP.ANGLE_WINDOW_LAYERS)):
        a = find(name, "ajslice.slicer.support")
        assert a is not None and a.value() == value and "[ASSUMED]" in a.source


def test_a_worker_chunk_gives_the_serial_result():
    """The job tuple (with the window's runs) survives pickling and gives the same layer verdict."""
    p = _prof("300")
    plan, k = _nail_plan(p, 30.0, 60.0, _arc_r_today)
    items = {}
    for c in plan.columns:
        for kk, x, y in c.centers:
            items.setdefault(kk, []).append(SUP._Item(c.id, Point(x, y), c.radius_mm, kk == c.k_start, True))
    secs = {L_.k: L_.polygons for L_ in plan.layers}
    job = (k, plan.layers[k].z_mm, secs[k], items[k], secs[k - 1], items[k - 1], p.layer_height_mm,
           [(j, secs[k - j], items[k - j]) for j in range(2, SUP.ANGLE_WINDOW_LAYERS + 1)])
    cfg = SUP._SupCfg(p.droplet_mm, math.tan(math.radians(p.critical_angle_deg)), p)
    (flags_w, n_w, rec_w), = SUP.support_chunk(pickle.loads(pickle.dumps([job])), cfg)
    flags_s, n_s, rec_s = SUP._support_layer(*job[:7], cfg, *job[7:])
    assert [f.message for f in flags_w] == [f.message for f in flags_s] and n_w == n_s
    assert rec_w.spot_kind == rec_s.spot_kind == ["flat"]
