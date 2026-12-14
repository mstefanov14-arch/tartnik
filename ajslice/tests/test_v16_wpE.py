"""v1.6: supports that make sense; a repair that adds the least (2026-11-10: "we shouldnt have supports
in the traditional removed way, and the ones we do have should make sense to the print (a printed wall, or angled strut
to make an overhang possible for instance.)").

* Under a slender ledge — a cantilever jutting from the part, at most GUSSET_MAX_LINES lines across — G1 and the repair
  build ONE wall as wide as the ledge, its top rising at the critical angle from the part, its sides vertical
  (`envelope._with_gussets`); a wide overhang, a ring or a ceiling held from two sides keeps the slope.
* Support material prints as a wall or a fill, never as a leaning drop column: the parts holding it are in
  ``meta["no_strut"]`` (classify's hook), which the design's plan carries so it reopens to the same build.
* A repair round that adds more than REPAIR_ROUND_MAX_SHARE of the design is rolled back and the next strategy tried.
* A ledge WARN (D5) is repaired like a FAIL: an optimized design carries no ledge warning.
* The repair's line says "filled: no wall or strut holds this" wherever it used a cone or a fill.
* G1's drops count with their PRINTED disc where they hold the layer above (M1), with the Arc radius where they are the
  design.

Every rule runs at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3) on SYNTHETIC shapes made
here (a square post with an arm, a round post with a diagonal arm, a cap on a stem, a slab on two posts, a stepped
post) — none of the maintainer's samples, no third-party model.  Numbers "(ours)".
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import math

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile, Severity, printed_arc_radius_for
from ajslice.optimize.contracts import PillarSpec, SectionStack
from ajslice.optimize.stack import section_parts, volume_mm3
from ajslice.pipeline import slice_sections

PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _stack(secs, p: ProcessProfile, name: str) -> SectionStack:
    h = p.layer_height_mm
    return SectionStack(list(secs), [(k + 0.5) * h for k in range(len(secs))], h, name)


def _disc(x, y, r):
    return Point(x, y).buffer(r, quad_segs=32)


def _fail_layers(res) -> list:
    return sorted({f.k for f in res.plan.flags if f.severity == Severity.FAIL})


#: SYNTHETIC (mm): a 60 µm square post 50 layers tall, then a 60 µm-wide arm reaching 200 µm past it for 8 layers
#: (a cantilever, 3.3 widths long)
L_ARM = [box(-0.03, -0.03, 0.03, 0.03)] * 50 + [box(-0.03, -0.03, 0.23, 0.03)] * 8
#: a Ø 70 µm round post, then a 50 µm-wide arm on the diagonal reaching 165 µm past it
_POST = _disc(0, 0, 0.035)
_DIAG_ARM = affinity.rotate(box(0, -0.025, 0.20, 0.025), 45, origin=(0, 0))
DIAG_ARM = [_POST] * 50 + [shapely.union_all([_POST, _DIAG_ARM])] * 8
#: a 300 µm block 50 layers tall with a 60 µm-wide arm on top reaching 150 µm out of its side for 6 layers (the wall
#: under it is a small share of the design: the repair may build it in one round)
BLOCK_ARM = [box(-0.15, -0.15, 0.15, 0.15)] * 50 + [shapely.union_all([box(-0.15, -0.15, 0.15, 0.15),
                                                                       box(0.1, -0.03, 0.3, 0.03)])] * 6
#: a Ø 60 µm stem under a Ø 400 µm cap (an overhang all round, 170 µm wide: a cone, not a wall)
CAP = [_disc(0, 0, 0.03)] * 40 + [_disc(0, 0, 0.2)] * 6
#: a 400 × 60 µm slab on two 60 µm posts 280 µm apart (a ceiling held from two sides: no wall between them)
SLAB = [shapely.union_all([box(-0.2, -0.03, -0.14, 0.03), box(0.14, -0.03, 0.2, 0.03)])] * 40 + \
    [box(-0.2, -0.03, 0.2, 0.03)] * 6


def _g1(secs, p, name):
    from ajslice.optimize.envelope import widen_below
    st = _stack(secs, p, name)
    w, rep = widen_below(st, p, intent="preserve", mode="shell", keep_openings=True)
    return st, w, rep


def _arm_frame(name):
    """(origin, unit along the arm, unit across it) of the arm shapes."""
    if name == "L_ARM":
        return (0.03, 0.0), (1.0, 0.0), (0.0, 1.0)
    c = math.cos(math.radians(45.0))
    return (0.0, 0.0), (c, c), (-c, c)


# --------------------------------------------------------------------------- #
# A wall under a slender ledge (G1)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name,secs,width_um", [("L_ARM", L_ARM, 60.0), ("DIAG_ARM", DIAG_ARM, 50.0)])
def test_g1_holds_a_slender_cantilever_with_one_wall_rising_at_the_angle(preset, name, secs, width_um):
    from ajslice.optimize.envelope import SLACK, step_mm
    p = _prof(preset)
    st, w, rep = _g1(secs, p, name)
    assert any(d.startswith("Walls:") for d in rep.details), rep.details
    o, u, v = _arm_frame(name)
    d_um = step_mm(p, p.layer_height_mm, slack=SLACK) * 1000.0
    k_arm = 50
    prev_reach = None
    widths = []
    for k in range(k_arm - 1, -1, -1):
        add = w.sections[k].difference(st.sections[k])
        if add.area * 1e6 < 50.0:                      # the wall has reached the post (or the substrate)
            break
        xy = shapely.get_coordinates(add)
        along = (xy[:, 0] - o[0]) * u[0] + (xy[:, 1] - o[1]) * u[1]
        across = (xy[:, 0] - o[0]) * v[0] + (xy[:, 1] - o[1]) * v[1]
        reach = float(along.max()) * 1000.0
        widths.append(float(across.max() - across.min()) * 1000.0)
        if prev_reach is not None:                     # the wall's top rises at the angle: ≤ one step a layer
            assert prev_reach - reach <= d_um * 1.05 + 0.05, (k, prev_reach, reach)
        prev_reach = reach
    assert len(widths) >= 10
    # one wall as wide as the ledge (after the slope first closes in to a cantilever 2 widths long): it never thins
    # out to a sliver, and its sides stay vertical from layer to layer (ours)
    assert min(widths) >= 0.6 * width_um, widths
    tail = widths[3:]
    assert max(tail) - min(tail) <= 0.5, tail


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name,secs", [("L_ARM", L_ARM), ("DIAG_ARM", DIAG_ARM)])
def test_a_cantilever_after_g1_prints_with_no_fail_and_its_support_is_no_drop_column(preset, name, secs):
    p = _prof(preset)
    st, w, _ = _g1(secs, p, name)
    res = slice_sections(w, p)
    assert _fail_layers(res) == [], (preset, name, [(f.k, f.code) for f in res.plan.flags
                                                    if f.severity == Severity.FAIL][:6])
    ns = w.meta.get("no_strut")
    assert ns is not None and sum(g is not None for g in ns) >= 10
    # no drop column stands in a layer's support part (support prints as a wall or a fill)
    for c in res.plan.columns:
        for (k, x, y) in c.centers:
            if ns[k] is not None:
                assert not ns[k].buffer(1e-6).contains(Point(x, y)), (c.id, k)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_wide_overhang_all_round_keeps_the_slope(preset):
    # a cap all round a stem (a ring 170 µm wide) is no cantilever: G1 builds no wall there, the slope as before
    p = _prof(preset)
    _, _, rep = _g1(CAP, p, "CAP")
    assert not any(d.startswith("Walls:") for d in rep.details), rep.details


@pytest.mark.parametrize("preset", PRESETS)
def test_only_a_cantilever_from_one_side_is_a_ledge_for_a_wall(preset):
    # the layer under a slab on two posts is held from two sides (a ceiling, not a ledge); an arm off one post is a
    # ledge; a short wedge (reaching about its width) converges by itself (ours)
    from ajslice.optimize.envelope import _slender_ledges, step_mm
    p = _prof(preset)
    d = step_mm(p, p.layer_height_mm)
    assert _slender_ledges(SLAB[-1], SLAB[0], d, p, design=SLAB[-1]) == []
    assert len(_slender_ledges(L_ARM[-1], L_ARM[0], d, p, design=L_ARM[-1])) == 1
    # a wall starts only under the part's own ledge, never under support the slope made (no `design` there)
    assert _slender_ledges(L_ARM[-1], L_ARM[0], d, p) == []
    wedge = shapely.union_all([L_ARM[0], box(0.03, -0.03, 0.09, 0.03)])            # reaches one width
    assert _slender_ledges(wedge, L_ARM[0], d, p, design=wedge) == []


@pytest.mark.parametrize("preset", PRESETS)
def test_a_wall_is_named_for_what_it_is(preset):
    # 2026-11-11: plain app text — the bracket-like arm's support is "Wall under the overhang", not
    # "Hollow support"; a cap's slope keeps its name
    from ajslice.optimize.candidates import candidate_name
    from ajslice.optimize.contracts import OpReport
    p = _prof(preset)
    _, _, rep = _g1(L_ARM, p, "L_ARM")
    assert rep.params["built"] == "wall" and rep.summary.startswith("Added a wall under the overhang, rising at")
    assert candidate_name([rep], p) == "Wall under the overhang"
    steep = OpReport(op="widen_below", params={**rep.params, "angle_deg": p.critical_angle_deg + 5.0})
    assert candidate_name([steep], p) == f"Wall under the overhang, rising at {p.critical_angle_deg + 5.0:g}°"
    _, _, rep_cap = _g1(CAP, p, "CAP")
    assert rep_cap.params["built"] == "shell" and candidate_name([rep_cap], p) == "Hollow support"


def test_the_wall_thresholds_are_registered_assumptions():
    from ajslice.assumptions import find
    from ajslice.optimize import envelope, repair
    for nm, mod in (("GUSSET_MAX_LINES", envelope), ("GUSSET_REACH_WIDTHS", envelope),
                    ("REPAIR_ROUND_MAX_SHARE", repair)):
        a = find(nm, mod.__name__)
        assert a is not None and "[ASSUMED]" in a.source and a.value() == getattr(mod, nm)
    assert repair.REPAIR_ROUND_MAX_SHARE == 0.25 and envelope.GUSSET_MAX_LINES == 2.0


# --------------------------------------------------------------------------- #
# the repair: a wall where one holds, "filled" where not; the round cap; ledge warnings
# --------------------------------------------------------------------------- #
def _repair(secs, p, name, **kw):
    from ajslice.optimize.repair import repair_until_printable
    st = _stack(secs, p, name)
    res = slice_sections(st, p)
    st2, reps, res2 = repair_until_printable(st, p, res, slice_fn=lambda s: slice_sections(s, p), **kw)
    return st, res, st2, reps, res2


@pytest.mark.parametrize("preset", PRESETS)
def test_the_repair_holds_a_cantilever_with_a_wall_and_says_so(preset):
    from ajslice.optimize.repair import REPAIR_ROUND_MAX_SHARE
    p = _prof(preset)
    st, res, st2, reps, res2 = _repair(BLOCK_ARM, p, "BLOCK_ARM")
    assert _fail_layers(res) and not _fail_layers(res2)
    lines = [d for r in reps for d in r.details]
    assert any("held by a wall as wide as the ledge" in d for d in lines), lines[:6]
    ns = st2.meta.get("no_strut")
    assert ns is not None and any(g is not None for g in ns)
    # each round within the cap (ours: a 60 µm wall under a 150 µm arm is a few % of the block)
    rounds = max(1, reps[0].params["rounds"])
    assert volume_mm3(st2) - volume_mm3(st) <= rounds * REPAIR_ROUND_MAX_SHARE * volume_mm3(st)


#: a 300 µm block 40 layers tall under a 350 µm square slab: a 25 µm ledge all round (a ring: no cantilever)
BLOCK_RIM = [box(-0.15, -0.15, 0.15, 0.15)] * 40 + [box(-0.175, -0.175, 0.175, 0.175)] * 4


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cone_or_a_fill_says_filled_no_wall_or_strut_holds_this(preset):
    p = _prof(preset)
    _, res, _, reps, res2 = _repair(BLOCK_RIM, p, "BLOCK_RIM")
    assert _fail_layers(res) and not _fail_layers(res2)
    lines = [d for r in reps for d in r.details if "supported by a" in d]
    assert lines and all(d.endswith("filled: no wall or strut holds this") for d in lines), lines[:4]


#: a 120 µm square post; at layer 20 it steps out on one side by `steps` allowed steps (1–3 steps: D5's ledge WARN),
#: then goes on up
def _stepped(p: ProcessProfile, steps: float):
    from ajslice.optimize.envelope import step_mm
    s = steps * step_mm(p, p.layer_height_mm, slack=0.0)
    return [box(-0.06, -0.06, 0.06, 0.06)] * 20 + [box(-0.06, -0.06, 0.06 + s, 0.06)] * 20


@pytest.mark.parametrize("preset", PRESETS)
def test_a_ledge_warning_is_repaired_like_a_fail(preset):
    from ajslice.optimize.repair import ledge_layers
    p = _prof(preset)
    st, res, st2, reps, res2 = _repair(_stepped(p, 2.0), p, "LEDGE")
    assert ledge_layers(res) == [20] and not _fail_layers(res)          # D5: a WARN, not a FAIL
    assert ledge_layers(res2) == [] and not _fail_layers(res2)         # an optimized design carries no ledge warning
    assert reps and reps[0].params["ledge_layers_before"] == 1 and reps[0].params["ledge_layers_after"] == 0
    assert "ledge warning" in reps[0].summary


#: SYNTHETIC: a 200 × 40 µm wall 30 layers tall with a 40 µm-thick shelf reaching 150 µm out of its end on top: the
#: wall under the shelf is more than half the design (ours) — no round under the cap holds it
SHELF = [box(-0.1, -0.02, 0.1, 0.02)] * 30 + [box(-0.1, -0.02, 0.25, 0.02)] * 6


@pytest.mark.parametrize("preset", PRESETS)
def test_a_needed_round_over_the_cap_stands_when_nothing_lighter_holds_it(preset):
    # 2026-11-11 (nothing in 1.6 may lose a 1.5 capability): the cap is tentative — the round is
    # set aside, the lighter strategy tried; when nothing lighter reaches 0 FAIL the set-aside round stands, and the
    # design's line says it added more than the cap, with the share
    from ajslice.optimize.repair import REPAIR_ROUND_MAX_SHARE
    p = _prof(preset)
    st, res, st2, reps, res2 = _repair(SHELF, p, "SHELF")
    assert _fail_layers(res) and not _fail_layers(res2)
    over = reps[0].params["over_cap"]
    assert over and all(o["share"] > REPAIR_ROUND_MAX_SHARE for o in over), reps[0].params
    lines = [d for d in reps[0].details if "kept: no lighter repair holds it" in d]
    assert len(lines) == len(over) and f"{over[0]['share']:.0%} of the design's volume" in lines[0], reps[0].details
    assert volume_mm3(st2) - volume_mm3(st) > REPAIR_ROUND_MAX_SHARE * volume_mm3(st)


def test_a_round_under_the_cap_is_kept_as_it_is():
    # the cap only matters past it: the block-and-arm repair (a few % a round) records nothing over the cap
    p = _prof("300-LFP")
    _, _, _, reps, res2 = _repair(BLOCK_ARM, p, "BLOCK_ARM")
    assert not _fail_layers(res2)
    assert reps[0].params["over_cap"] == [] and reps[0].params["rolled_back"] == []


# --------------------------------------------------------------------------- #
# the design's plan carries the support's parts (D4: it reopens to the same build)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_the_plan_of_a_design_with_a_wall_reopens_to_the_same_build(preset):
    from ajslice.optimize.candidates import design_plan_doc, design_plan_stack, plan_reopen_check, settle_flags
    p = _prof(preset)
    _, w, _ = _g1(L_ARM, p, "L_ARM")
    res = slice_sections(w, p)
    settle_flags(w, res, p)                            # (as the optimizer settles a design before its plan is tested)
    doc = json.loads(json.dumps(design_plan_doc(w, p, res), default=str))
    st2, _ = design_plan_stack(doc)
    a = [g is not None for g in w.meta["no_strut"]]
    b = [g is not None for g in st2.meta["no_strut"]]
    assert a == b and any(a)
    why, _rec = plan_reopen_check(w, res, p)
    assert why is None, why


# --------------------------------------------------------------------------- #
# the hand-over: G1's drops — printed where they hold, Arc radius where they are the design
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_g1_counts_a_drop_by_its_printed_disc_where_it_holds_the_layer_above(preset):
    from ajslice.optimize.envelope import _drops, layer_geometry_of
    p = _prof(preset)
    r = 0.016
    st = _stack([box(0.1, 0.1, 0.2, 0.2)] * 4, p, "DROPS")
    st.pillars = [PillarSpec(id="XP_t", k0=0, radius_mm=r, centers=[(0.0, 0.0)] * 4)]
    rp = printed_arc_radius_for(p, r)
    assert abs(_drops(st, 1).area - math.pi * r * r) < 0.02 * math.pi * r * r            # the design (ArcR)
    assert abs(_drops(st, 1, p).area - math.pi * rp * rp) < 0.02 * math.pi * rp * rp    # what prints (M1)
    held = layer_geometry_of(list(st.sections), st, 1, p)
    assert held.contains(Point(0.0, rp * 0.98)) and not _drops(st, 1).contains(Point(0.0, rp * 0.98))
