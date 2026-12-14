"""v1.6: what the optimizer makes prints with 0 FAIL under the printed check (the binding rule: "An
optimized design never FAILs in the program's own slice").

* Fix 1 — the slicer prints within the design where it can: a strut section whose one drop prints a disc (M1) reaching
  more than one allowed step past what prints on the layer below, while the section itself does not (a non-round bit,
  a short column on a body's edge), prints traced inside its outline instead (`classify._drops_jutting`).  A section
  whose DESIGN juts (a nail's head) keeps its drop and still FAILs; a post on a pad and a bit away from the edge are
  still drop columns.
* Fix 2 — the optimizer judges what prints: `skeleton.support_below` sees a hole narrower than the min trace printed
  over, as the slicer does (a hollow that closes upward ends in a flat ceiling); G3 seats a re-angled strut's first
  drop by its PRINTED disc (`skeleton._seat_struts`); G1 leaves no crumb the slicer would widen to a line
  (`envelope._drop_crumbs`).
* Fix 3 — one cause, one verdict: a moving drop whose step already FAILs ANGLE is ANGLE's (SUPPORT does not repeat
  it); a moving drop whose step ANGLE passes, or that grows, is still SUPPORT's.

Every rule runs at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3), on SYNTHETIC shapes made
here (blocks, discs, a closing hollow) — none of the maintainer's samples, no third-party model.  Numbers "(ours)".
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import BuildPlan, Column, ProcessProfile, Severity, SliceLayer, printed_arc_radius_for
from ajslice.optimize.contracts import PillarSpec, SectionStack
from ajslice.pipeline import slice_sections
from ajslice.slicer.support import check_support

PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _step(p: ProcessProfile) -> float:
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _stack(secs, p: ProcessProfile, name: str) -> SectionStack:
    h = p.layer_height_mm
    return SectionStack(list(secs), [(k + 0.5) * h for k in range(len(secs))], h, name)


def _disc(x, y, r):
    return Point(x, y).buffer(r, quad_segs=32)


def _fail_layers(res) -> list:
    return sorted({f.k for f in res.plan.flags if f.severity == Severity.FAIL})


def _support_fails(res) -> list:
    return sorted({f.k for f in res.plan.flags if f.severity == Severity.FAIL and f.code == "SUPPORT"})


# --------------------------------------------------------------------------- #
# fix 1: a drop that juts past what prints below, on a section that does not, prints traced
# --------------------------------------------------------------------------- #
#: SYNTHETIC (mm): a 400 × 300 µm block 20 layers tall, then a 70 × 50 µm bit for 3 layers in its corner (inside the
#: block's outline) — its one drop (D1: Ø ≈ 67 µm printed) would stand 8.4 µm past the block's edge (ours)
CORNER_BIT = [box(0, 0, 0.4, 0.3)] * 20 + [box(0.33, 0.25, 0.4, 0.3)] * 3
#: the same bit in the middle of the block: its drop lands on the block — a drop column as before
CENTRE_BIT = [box(0, 0, 0.4, 0.3)] * 20 + [box(0.165, 0.125, 0.235, 0.175)] * 3
#: a Ø 400 µm disc, then one layer of a D-shaped bit at its rim (a Ø 90 µm disc cut by the rim; centroid inside)
D_BIT = [_disc(0, 0, 0.2)] * 20 + [_disc(0.175, 0, 0.045).intersection(_disc(0, 0, 0.2))]
#: a nail: a Ø 60 µm post, then a Ø 110 µm head — the DESIGN juts 25 µm in one layer
NAIL_HEAD = [_disc(0, 0, 0.03)] * 20 + [_disc(0, 0, 0.055)] * 5
#: a Ø 60 µm post standing on a 300 µm pad
POST_ON_PAD = [box(-0.15, -0.15, 0.15, 0.15)] * 5 + [_disc(0, 0, 0.03)] * 30


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name,secs", [("corner_bit", CORNER_BIT), ("d_bit", D_BIT)])
def test_a_bit_whose_drop_would_jut_past_the_body_prints_traced_inside_its_outline(preset, name, secs):
    p = _prof(preset)
    res = slice_sections(_stack(secs, p, name), p, name=name)
    top = range(20, len(secs))
    assert not [c for c in res.plan.columns if any(k in top for k, _, _ in c.centers)], name      # no drop there
    assert res.classify_counts.get("strut_drop_jut", 0) == len(top)
    on_top = [f for f in res.plan.paths if f.k in top]
    assert on_top and all(f.kind in ("wall", "outline", "fill") for f in on_top)
    assert not any(f.id.endswith("_fallback") for f in on_top)      # never its outline on the contour (D2)
    assert _fail_layers(res) == [] and res.layer_status_counts().get("fail", 0) == 0
    assert not [f for f in res.plan.flags if f.code == "SKELETON" and f.severity == Severity.WARN]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_drop_that_would_jut_is_past_one_step_and_the_section_is_not(preset):
    """The premise of the corner bit, measured (ours): the drop a column would print there reaches past the block by
    more than one step; the bit's own outline stays inside the block."""
    p = _prof(preset)
    from ajslice.slicer.classify import strut_arc_radius_mm
    bit = CORNER_BIT[20]
    w = 2.0 * math.sqrt(bit.area / math.pi)                      # its area-equivalent width (D1)
    pr = printed_arc_radius_for(p, strut_arc_radius_mm(p, w))
    c = bit.centroid
    jut = (c.y + pr) - 0.3                                       # the disc's top edge past the block's edge at y = 300
    assert jut > _step(p) and jut == pytest.approx(0.0084, abs=0.0006)
    assert box(0, 0, 0.4, 0.3).contains(bit)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_bit_away_from_the_edge_and_a_post_on_a_pad_are_still_drop_columns(preset):
    p = _prof(preset)
    res = slice_sections(_stack(CENTRE_BIT, p, "centre_bit"), p, name="centre_bit")
    assert [(c.k_start, len(c.centers)) for c in res.plan.columns] == [(20, 3)]
    assert res.classify_counts.get("strut_drop_jut", 0) == 0 and _fail_layers(res) == []
    res = slice_sections(_stack(POST_ON_PAD, p, "post"), p, name="post")
    assert [(c.k_start, len(c.centers)) for c in res.plan.columns] == [(5, 30)]
    assert res.classify_counts.get("strut_drop_jut", 0) == 0 and _fail_layers(res) == []
    assert not [f for f in res.plan.flags if f.severity in (Severity.WARN, Severity.FAIL)]


@pytest.mark.parametrize("preset", PRESETS)
def test_a_head_whose_design_juts_keeps_its_drop_and_still_fails(preset):
    p = _prof(preset)
    res = slice_sections(_stack(NAIL_HEAD, p, "nail"), p, name="nail")
    assert res.classify_counts.get("strut_drop_jut", 0) == 0
    head = [c for c in res.plan.columns if c.k_start == 20]
    assert len(head) == 1 and len(head[0].centers) == 5           # the head is one drop column, as designed
    assert _support_fails(res) == [20]


# --------------------------------------------------------------------------- #
# fix 3: one cause, one verdict
# --------------------------------------------------------------------------- #
def _plan(p: ProcessProfile, cols: list, n: int = 4) -> BuildPlan:
    h = p.layer_height_mm
    return BuildPlan("t", p, layers=[SliceLayer(k=k, z_mm=(k + 0.5) * h) for k in range(n)], columns=cols)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_lean_below_critical_is_angles_alone(preset):
    from ajslice.rules.constraints import check_columns
    p = _prof(preset)
    dx = p.layer_height_mm / math.tan(math.radians(10.0))            # 10° steps: below every preset's angle
    lean = Column("P000", [(k, dx * k, 0.0) for k in range(4)], radius_mm=p.droplet_mm / 2.0)
    plan = _plan(p, [lean])
    assert check_support(plan).flags == []
    assert [(f.code, f.k) for f in check_columns(plan) if f.severity == Severity.FAIL] == [("ANGLE", k) for k in (1, 2, 3)]


@pytest.mark.parametrize("preset", PRESETS)
def test_a_moving_drop_that_grows_past_the_step_is_still_supports(preset):
    """Item 2's intent: an uneven step of a leaning strut.  A drop that moves half a step (ANGLE passes) and whose ArcR
    grows by 3 steps juts 3.5 steps past the drop below — SUPPORT's FAIL; and a drop whose step FAILs ANGLE but that
    also grows stays SUPPORT's (only a moving drop no wider than the one below is left to ANGLE)."""
    from ajslice.rules.constraints import check_columns
    p = _prof(preset)
    L = _step(p)
    r = p.droplet_mm / 2.0
    grow = Column("P000", [(0, 0.0, 0.0), (1, 0.0, 0.0), (2, 0.5 * L, 0.0), (3, 0.5 * L, 0.0)], radius_mm=r,
                  radii={2: r + 3.0 * L, 3: r + 3.0 * L})
    plan = _plan(p, [grow])
    assert [(f.feature_id, f.k, f.severity) for f in check_support(plan).flags] == [("P000", 2, Severity.FAIL)]
    assert not [f for f in check_columns(plan) if f.code == "ANGLE"]
    far = Column("P001", [(0, 1.0, 0.0), (1, 1.0, 0.0), (2, 1.0 + 4.0 * L, 0.0)], radius_mm=r, radii={2: r + 1.0 * L})
    plan = _plan(p, [far], n=3)
    assert [(f.feature_id, f.k) for f in check_support(plan).flags] == [("P001", 2)]
    assert [(f.code, f.k) for f in check_columns(plan) if f.severity == Severity.FAIL] == [("ANGLE", 2)]


# --------------------------------------------------------------------------- #
# fix 2: the optimizer judges what prints
# --------------------------------------------------------------------------- #
def _closing_hollow(p: ProcessProfile, outer, hole) -> list:
    """SYNTHETIC: a floor, then a hollow narrowing upward at 0.8 × the step limit from 40 µm across to nothing — within
    the angle as designed — then a lid.  Where it drops under the 30 µm min trace the slicer prints it over (since 1.8
    F1 a closing, not a flat ceiling; it was a ceiling about 15 µm out, ours)."""
    step = 0.8 * _step(p)
    secs = [outer] * 5
    r = 0.020
    while r > 0:
        secs.append(outer.difference(hole(r)))
        r -= step
    return secs + [outer] * 5


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("shape", ["round_hole_in_a_square", "square_hole_in_a_disc"])
def test_support_below_carries_a_ceiling_the_slicer_makes_of_a_hole_under_the_min_trace(preset, shape):
    from ajslice.optimize.skeleton import support_below
    from ajslice.optimize.stack import derive
    p = _prof(preset)
    if shape == "round_hole_in_a_square":
        secs = _closing_hollow(p, box(-0.1, -0.1, 0.1, 0.1), lambda r: _disc(0, 0, r))
    else:
        secs = _closing_hollow(p, _disc(0, 0, 0.12), lambda r: box(-r, -r, r, r))
    st = _stack(secs, p, shape)
    f0 = _support_fails(slice_sections(st, p, name=shape))
    # 2026-12-02 (1.8 F1): the hollow closes within the angle down to a last gap under the min
    # trace — a closing, not a flat ceiling: no SUPPORT FAIL as built any more (was: one FAIL, the printed-over gap)
    assert f0 == []
    out, added = support_below(st.sections, p)
    # 2026-12-03 (1.8 E6): the optimizer judges by the slicer's rule — the printed-over gap is the last gap of a
    # closing, no ceiling, so no post stands under it: nothing is added (was: > 0, a post under the gap)
    assert sum(added) == 0
    for k in range(st.n_layers):                                 # only adds
        assert out[k].buffer(1e-9).contains(st.sections[k])
    assert _fail_layers(slice_sections(derive(st, sections=out), p, name=shape)) == []


def test_printed_over_keeps_a_kept_open_hole_open():
    from ajslice.optimize.skeleton import printed_over
    p = _prof("300")
    hole = _disc(0, 0, 0.010)                                    # 20 µm across: under the 30 µm min trace
    g = box(-0.1, -0.1, 0.1, 0.1).difference(hole)
    assert printed_over(g, p).area == pytest.approx(0.04, rel=1e-6)            # printed over
    kept = printed_over(g, p, keep=hole)
    assert not kept.intersects(hole.buffer(-1e-6)) and kept.area == pytest.approx(g.area, rel=1e-9)
    wide = box(-0.1, -0.1, 0.1, 0.1).difference(_disc(0, 0, 0.03))
    assert printed_over(wide, p) is wide                          # a 60 µm hole prints open


@pytest.mark.parametrize("preset", PRESETS)
def test_g3_seats_a_struts_first_drop_by_its_printed_disc(preset):
    """A leg (a one-line disc column) and a G3 strut whose lower end sits 6 µm off the leg's centre (`reangle` puts it
    on its parent's centroid track, which a brace stub pulls aside): its printed first drop would reach ≈ 6 µm past the
    leg — over 3 steps at every preset (ours).  Seated, it stands within the step and still leans at ≥ θc."""
    from ajslice.optimize.skeleton import WIDEN_FRACTION, _printed_below, _seat_struts, min_drop_r
    p = _prof(preset)
    L, h = float(p.line_width_mm), p.layer_height_mm
    tan_t = math.tan(math.radians(p.critical_angle_deg + 2.0))
    leg = [_disc(0, 0, L / 2.0)] * 110
    n = 90
    reach = n * h / tan_t
    a = (0.006, 0.0)
    centers = [(a[0] + reach * i / n, a[1]) for i in range(n + 1)]
    st = SectionStack(leg, [(k + 0.5) * h for k in range(110)], h, "leg",
                      pillars=[PillarSpec(id="G3_strut0", k0=10, centers=list(centers), radius_mm=min_drop_r(p))])
    pr = printed_arc_radius_for(p, min_drop_r(p))
    B = _printed_below(st, p, 9)
    assert not B.buffer(_step(p)).contains(_disc(*a, pr))                    # as re-angled: past the step
    assert _seat_struts(st, p) == 1
    c = st.pillars[0].centers
    assert B.buffer(WIDEN_FRACTION * _step(p) * 1.0001).contains(_disc(*c[0], pr))
    assert c[-1] == pytest.approx(centers[-1]) and len(c) == len(centers)
    lean = math.degrees(math.atan2(n * h, math.hypot(c[-1][0] - c[0][0], c[-1][1] - c[0][1])))
    assert lean >= p.critical_angle_deg
    assert _seat_struts(st, p) == 0                                           # seated: nothing more to move


def test_g1_drops_its_own_crumbs_and_keeps_the_designs():
    from ajslice.optimize.envelope import _drop_crumbs
    p = _prof("300-LFP")
    base = box(0, 0, 0.2, 0.2)
    crumb = box(0.3, 0.3, 0.3011, 0.3011)                         # 1.2 µm²: a numerical crumb (ours)
    design_bit = box(-0.3, -0.3, -0.2989, -0.2989)                # the same size, but the design's own
    st = _stack([shapely.union_all([base, design_bit])] * 3, p, "c")
    secs = [shapely.union_all([base, design_bit, crumb])] * 3
    out = _drop_crumbs(st, secs, p)
    for g in out:
        assert not g.intersects(crumb) and g.intersects(design_bit) and g.contains(base)
