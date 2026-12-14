"""1.8 (package E6, stage A): the optimizer judges a closing by the slicer's rule (`docs/v1.8/POINTED_TOP.md`
§2).  A hole whose ceiling steps in within the critical angle down to a last gap narrower than one trace is a closing
since package F1 (`slicer.support._closings`): the slicer prints it.  The optimizer's own judgements of it follow:

* the repair's spot search (`repair.local_spots`) and its roofed holes (`repair._roofed_holes`) take the last gaps
  out, as the SUPPORT check does — a closing is never filled, a bridge still is;
* `skeleton.support_below` stands no post under a printed-over hole (the gap is no ceiling);
* a room whose ceiling the ORIGINAL's own slice holds (`elements.Element.ceiling_ok0`) is kept as it is by the
  design-element redesign (`openings.redesign`: viable, no column built); a flat-ceilinged room still gets columns;
* `openings.vault_prints` says what the slicer says (a vault prints).

SYNTHETIC shapes built here as section stacks (nothing is read from a file), at preset 300 (30 µm droplet, 2 µm
layer, 40°) and at preset 300-LFP."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.optimize import elements as EL
from ajslice.optimize import repair as R
from ajslice.optimize.contracts import SectionStack
from ajslice.pipeline import slice_sections

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def step(p) -> float:
    """δ = layer height / tan(critical angle), mm."""
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _stack(secs, p, name) -> SectionStack:
    dz = p.layer_height_mm
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=f"SYNTH_{name}")


def room(p, top: str, door: bool = True) -> SectionStack:
    """SYNTHETIC: a 300 µm block with a 120 µm square room from layer 10, a 60 µm door from the −x face to the room's
    middle from layer 10 whose top is pointed (/\\: it narrows by 0.8 δ a side a layer from layer 30 until it is gone),
    and the room's ceiling either pointed (the room narrows by 0.8 δ a side a layer from layer 40 down to a last hole
    20 µm across or less — narrower than the 30 µm min trace, printed over: a closing — then a solid roof) or flat (a
    solid roof at layer 60: a bridge).  ``door=False``: a sealed cavity."""
    d = step(p)
    outer = box(0.0, 0.0, 0.3, 0.3)
    secs = []
    k = 0
    while True:
        if k < 10:
            g = outer
        else:
            half = 0.06 if (k < 40 or top == "flat") else 0.06 - 0.8 * d * (k - 39)
            if (top == "flat" and k >= 60) or (top != "flat" and k > 40 and half <= 0.010 - 0.8 * d):
                secs += [outer] * 10
                break
            g = outer.difference(box(0.15 - half, 0.15 - half, 0.15 + half, 0.15 + half))
            dh = 0.03 if k < 30 else 0.03 - 0.8 * d * (k - 29)
            if door and dh > 0:
                g = g.difference(box(-0.01, 0.15 - dh, 0.15, 0.15 + dh))
        secs.append(g)
        k += 1
    return _stack(secs, p, f"room_{top}")


@pytest.mark.parametrize("preset", PRESETS)
def test_vault_prints_follows_the_slicer(preset):
    from ajslice.optimize.openings import vault_prints
    p = profile(preset)
    ok, num = vault_prints(p, p.layer_height_mm)
    assert ok and num["last_gap_um"] == pytest.approx(p.min_trace_um)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_roofed_hole_is_filled_only_where_its_roof_is_a_bridge(preset):
    p = profile(preset)
    mt, d = p.min_trace_mm, step(p)
    outer = box(-0.1, -0.1, 0.1, 0.1)
    r = 0.5 * mt + 0.5 * d                             # a hole just wider than the min trace on layer j
    new = outer.difference(Point(0, 0).buffer(r, 64))
    zone = box(-0.05, -0.05, 0.05, 0.05)
    # the layer above: the hole stepped in by half a step a side — under the min trace, printed over: a closing
    gap = Point(0, 0).buffer(r - 0.5 * d, 64)
    above = outer                                      # as the slicer sees it (the gap filled)
    assert R._roofed_holes(new, above, zone, mt, above_gaps=gap, d=d) == []
    # the old judgement (no gaps given): a flat ceiling, filled
    assert len(R._roofed_holes(new, above, zone, mt)) == 1
    # a solid roof (no gap): a bridge, filled
    assert len(R._roofed_holes(new, above, zone, mt, above_gaps=shapely.Polygon(), d=d)) == 1
    # a gap that steps in by 3 δ a side: the ring past the step is a bridge, filled
    gap3 = Point(0, 0).buffer(r - 3 * d, 64)
    assert len(R._roofed_holes(new, above, zone, mt, above_gaps=gap3, d=d)) == 1


@pytest.mark.parametrize("preset", PRESETS)
def test_the_repairs_spot_search_takes_the_last_gap_out(preset):
    p = profile(preset)
    mt, d = p.min_trace_mm, step(p)
    outer = box(-0.1, -0.1, 0.1, 0.1)
    r = 0.5 * mt + 0.5 * d
    below = outer.difference(Point(0, 0).buffer(r, 64))
    gap = Point(0, 0).buffer(r - 0.5 * d, 64)
    w = R._Work(views=[below, outer], adds=[R.EMPTY, R.EMPTY], profile=p, mt=mt, w_core=1.05 * mt, keep=None,
                droplet=p.droplet_mm)
    lim = lambda k: p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))   # noqa: E731
    assert [f.k for f in R.local_spots(w, [1], lim)] == [1]          # no gaps known: the old spot
    w.gaps = [R.EMPTY, gap]
    assert R.local_spots(w, [1], lim) == []                         # the last gap: no spot


@pytest.mark.parametrize("preset", PRESETS)
def test_support_below_stands_no_post_under_a_closing(preset):
    from ajslice.optimize.skeleton import support_below
    p = profile(preset)
    from ajslice.optimize.stack import section_parts
    from ajslice.slicer.slice import close_subtrace_holes
    d = step(p)                                         # a sealed round cavity whose ceiling closes within the
    outer, secs, r = box(0.0, 0.0, 0.3, 0.3), [], 0.06  # angle (0.8 δ a layer) down to a last hole ≤ 20 µm across
    secs += [outer] * 10 + [outer.difference(Point(0.15, 0.15).buffer(r, 64))] * 30
    while r > 0.010:
        r -= 0.8 * d
        secs.append(outer.difference(Point(0.15, 0.15).buffer(r, 64)))
    st = _stack(secs + [outer] * 10, p, "round_cavity")
    assert slice_sections(st, p, name=st.name).layer_status_counts().get("fail", 0) == 0
    out, added = support_below(st.sections, p)
    # nothing that changes the print: whatever the slopes add lies in a hole the slicer prints over anyway (the last
    # 20 µm hole under the roof); no post (one min-trace core) stands under it any more
    for k, (a, b) in enumerate(zip(st.sections, out)):
        extra = b.difference(a)
        if extra.area <= 1e-12:
            continue
        printed, _, _ = close_subtrace_holes(section_parts(a), p.min_trace_mm)
        assert extra.difference(shapely.union_all(printed)).area <= 1e-9, (k, extra.area)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_room_whose_ceiling_closes_is_kept_as_it_is(preset):
    from ajslice.optimize.openings import redesign
    p = profile(preset)
    for top, held in (("pointed", True), ("flat", False)):
        st = room(p, top)
        res = slice_sections(st, p, name=st.name)
        n_fail = res.layer_status_counts().get("fail", 0)
        assert (n_fail == 0) == held, (top, n_fail)
        els = EL.find_elements(st, p)
        EL.classify_hollows(els, st, p)
        EL.with_print_shares(els, res, p)
        sp = [e for e in els if e.is_space]
        assert len(sp) == 1, [(e.kind, e.roofed, e.hollow) for e in els]
        e = sp[0]
        assert e.ceiling_ok0 is held
        if not held:
            continue
        assert e.share_print0 >= EL.VIABLE_SHARE
        rd = redesign(st, p, els, slice_fn=lambda s_: slice_sections(s_, p), height_um=len(st.sections) * 2.0)
        assert e.viable and e.info.get("held") and e.redesign == ""
        assert rd.stack is st                                      # nothing built in it
        assert rd.keep_open is not None and any(g is not None and not g.is_empty for g in rd.keep_open)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("width_um", [40, 60, 120])
def test_a_flat_roof_over_a_sealed_room_is_still_a_bridge(preset, width_um):
    """The user's rule: a flat roof is a bridge and fails.  A sealed room under a flat roof, as wide as or wider than
    the min trace: the slicer FAILs it, `ceiling_ok0` is False (the redesign does not keep it as it is), the repair's
    roofed-hole test fills it, and support_below still holds the roof."""
    from ajslice.optimize.skeleton import support_below
    p = profile(preset)
    h = width_um / 2000.0
    outer = box(0.0, 0.0, 0.3, 0.3)
    secs = [outer] * 10 + [outer.difference(box(0.15 - h, 0.15 - h, 0.15 + h, 0.15 + h))] * 30 + [outer] * 10
    st = _stack(secs, p, f"sealed_flat_{width_um}")
    res = slice_sections(st, p, name=st.name)
    assert res.layer_status_counts().get("fail", 0) >= 1
    els = EL.find_elements(st, p)
    EL.classify_hollows(els, st, p)
    EL.with_print_shares(els, res, p)
    sp = [e for e in els if e.is_space]
    assert len(sp) == 1 and sp[0].ceiling_ok0 is False
    hole = box(0.15 - h, 0.15 - h, 0.15 + h, 0.15 + h)
    assert len(R._roofed_holes(secs[20], outer, hole.buffer(0.01), p.min_trace_mm, above_gaps=shapely.Polygon(),
                               d=step(p))) == 1
    out, added = support_below(secs, p)
    assert sum(added) > 0
