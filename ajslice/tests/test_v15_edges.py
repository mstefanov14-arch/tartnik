"""
v1.5 builder E (Mike 2026-11-09 11:51: "make the printed file as close to the 3D body as possible, while maintaining
printability via AJ … so yes, whatever would clear those ridges"):

* E1 — the outline bead runs inside the outline, decided PER BODY over its whole height (`slicer.classify._body_edges`),
  a wall thinner than one line keeps its outline on the design only there (`edge_outline`, "partial"), and an edge next
  to a kept-open space (`stack.meta["keep_open"]`) always gets the bead inside the material; flat pads (the same solid,
  isolated section on every layer) keep the centred bead and their full coverage.
* parent P3 — `stack.meta["traced"]`: a section there is never a strut drop, it prints outline + fill, bead inside.
* E2 — one printed size for an Arc (`model.printed_arc_radius_mm`): the as-printed preview = the checks = the pin design.

SYNTHETIC shapes only (shapely polygons stacked into a `SectionStack`, or extruded).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from ajslice.model import ProcessProfile, printed_arc_radius_mm
from ajslice.optimize.contracts import SectionStack
from ajslice.pipeline import slice_mesh_obj, slice_sections
from ajslice.preview.coverage import deposited_geometry, is_dense, layer_coverage
from ajslice.slicer.classify import edge_outline
from ajslice.tests._extrude import extrude

H = 0.002                                   # layer height (mm)


@pytest.fixture(scope="module", params=[300, "300-LFP"])
def prof(request):
    return ProcessProfile.from_nozzle(request.param)


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)


def _stack(secs, meta=None, name="synthetic"):
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * H for k in range(len(secs))], layer_height_mm=H,
                        name=name, meta=dict(meta or {}))


def _hole_width_um(plan, k, c):
    """The printed opening across a hole centred at c: 2 × the distance from c to the deposit (µm)."""
    return 2000.0 * Point(*c).distance(deposited_geometry(plan, k))


def _outline_offset_um(plan, k):
    """(printed area − design area) / design perimeter, µm: +L/2 for a bead centred on the outline, ~0 inside it."""
    D, P = plan.design[k], deposited_geometry(plan, k)
    return (P.area - D.area) / D.length * 1000.0


# --------------------------------------------------------------------------- #
# E1 — one placement per body
# --------------------------------------------------------------------------- #
def test_a_body_that_switched_between_layers_prints_one_way(prof):
    """Before 1.5: layers with the hole were inset, the solid layers above and below on the contour — the printed wall
    stepped out and back by L/2.  Now the body has one placement: inset on every layer, the outline on the model."""
    block = box(0, 0, 0.6, 0.6)
    holed = block.difference(Point(0.3, 0.3).buffer(0.1, quad_segs=32))
    secs = [block] * 4 + [holed] * 4 + [block] * 4
    res = slice_sections(_stack(secs), prof)
    c = res.classify_counts
    assert c["edge_contour"] == 0 and c["edge_fallback"] == 0 and c["edge_inset"] == len(secs)
    L = prof.line_width_um
    # the outer edge on the model (a preset whose bead widens as layers stack, 300-LFP's width table, stands out by
    # half that widening: the preview's own model, the same on every placement)
    offs = [_outline_offset_um(res.plan, k) - (prof.line_width_at_um(k + 1) - L) / 2.0 for k in (0, 3, 4, 7, 8, 11)]
    assert max(offs) - min(offs) < 0.1 * L                     # no L/2 step between layers
    assert all(abs(o) < 0.1 * L for o in offs)
    # the edge mode the user can still pick: "contour" keeps everything on the contour, one way too
    cc = slice_sections(_stack(secs), prof, edge="contour").classify_counts
    assert cc["edge_inset"] == 0 and cc["edge_contour"] == len(secs)


def test_a_solid_3d_body_is_inset_and_a_flat_pad_keeps_the_contour(p300):
    """The flat-pad exception is per body: the same solid isolated section on every layer (a pad) keeps the centred
    bead; a solid body whose section changes (a stepped cone) is inset like any other body.

    v1.6 D2 (Mike 2026-11-10, "the outer boundary of any print should be the outer edge of any line or printed
    droplet"): the flat-pad exception is gone — in "auto" the pad is inset like the cone (was: 6 sections on the
    contour, 1 pad body); the centred bead is *Full coverage*, ``edge="contour"``, the user's choice."""
    cone = [Point(0, 0).buffer(0.4 - 0.01 * k, quad_segs=32) for k in range(12)]
    rc = slice_sections(_stack(cone), p300).classify_counts
    assert rc["edge_contour"] == 0 and rc["edge_inset"] == 12
    pad = [Point(0, 0).buffer(0.4, quad_segs=32)] * 6
    rp = slice_sections(_stack(pad), p300).classify_counts
    assert rp["edge_inset"] == 6 and rp["edge_contour"] == 0
    rf = slice_sections(_stack(pad), p300, edge="contour").classify_counts
    assert rf["edge_inset"] == 0 and rf["edge_contour"] == 6


@pytest.mark.parametrize("shape", ["disc", "square", "triangle"])
def test_a_flat_pad_keeps_full_coverage(prof, shape):
    """Flat 2D pads (extruded, solid, isolated): every layer covered in full, as before 1.5 (ours, 2026-11-09: the inset
    bead would leave a 1 mm disc at 99.89 %, a 1 mm square at 99.93 %, a triangle's acute corners 19 µm gaps).

    v1.6 D2 (Mike 2026-11-10): full coverage is *Full coverage* (``edge="contour"``), the user's explicit choice — in
    "auto" a pad prints inside its outline like every body (was: on the contour by the flat-pad rule); there it is
    covers all but its rim and corners (≥ 99 %; ours) and nothing prints outside the pad."""
    g = {"disc": Point(0, 0).buffer(0.5, quad_segs=32), "square": box(-0.5, -0.5, 0.5, 0.5),
         "triangle": Polygon([(0, 0), (1.0, 0), (0.5, 0.8)])}[shape]
    plan = slice_mesh_obj(extrude(g, 0.008), prof, cal_box_mm=None, workers=1, edge="contour").plan
    covs = [layer_coverage(plan, L.k) for L in plan.layers if L.polygons]
    assert covs and all(is_dense(c) for c in covs)
    assert min(c.coverage for c in covs) == 1.0 or min(c.coverage for c in covs) >= 1.0 - 1e-4
    auto = slice_mesh_obj(extrude(g, 0.008), prof, cal_box_mm=None, workers=1).plan
    covs = [layer_coverage(auto, L.k) for L in auto.layers if L.polygons]
    assert covs and min(c.coverage for c in covs) >= 0.99
    sec = shapely.union_all(auto.layers[0].polygons)                      # (the slice centres the part)
    assert deposited_geometry(auto, 0).difference(sec.buffer(0.0005)).is_empty


def test_a_wall_thinner_than_a_line_keeps_the_rest_of_the_section_inset(p300):
    """A 40 µm wall between a hole and the outside: the full inset would open the hole to the outside, and before 1.5
    the whole section went back on the contour.  Now only the part within one line of that wall does: the hole prints
    at its width, the outer edge is on the model away from the wall, and the wall is printed."""
    hole_c, r_h = (0.0, 0.0), 0.055
    part = box(-0.3, -0.095, 0.3, 0.3).difference(Point(*hole_c).buffer(r_h, quad_segs=32))   # wall 40 µm at y < 0
    res = slice_sections(_stack([part] * 6), p300)
    c = res.classify_counts
    assert c["edge_fallback"] == 0 and c["edge_partial"] == 6
    for k in range(6):
        assert _hole_width_um(res.plan, k, hole_c) == pytest.approx(2000 * r_h, abs=2.0)
        dep = deposited_geometry(res.plan, k)
        assert dep.intersection(box(-0.01, -0.095, 0.01, -0.055)).area == pytest.approx(0.02 * 0.04, rel=1e-3)
        far = box(0.15, 0.2, 0.3, 0.3)                       # a corner far from the wall: nothing beyond the model
        assert dep.intersection(far.buffer(0.03)).difference(part).area < 1e-9


# --------------------------------------------------------------------------- #
# E1 — keep-open edges
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("edge", ["auto", "contour"])
def test_a_keep_open_hole_keeps_its_width_as_printed(prof, edge):
    """`stack.meta["keep_open"]` (a pin's hole): its edge always gets the bead inside the material — even where the
    rest of the section is on the contour (edge "contour"; and a 45 µm wall to the outside) — so the hole prints at its
    design width on every layer (± 2 µm)."""
    hole_c, r_h = (0.0, 0.0), 0.0536                                     # the manta wing tip's 107 µm loop hole
    hole = Point(*hole_c).buffer(r_h, quad_segs=32)
    part = box(-0.3, -(r_h + 0.045), 0.3, 0.3).difference(hole)         # 45 µm wall at y < 0
    n = 8
    plain = slice_sections(_stack([part] * n), prof, edge=edge)
    kept = slice_sections(_stack([part] * n, meta={"keep_open": [hole] * n}), prof, edge=edge)
    L = prof.line_width_um
    for k in range(n):
        # (a preset whose bead widens as layers stack — 300-LFP's width table, 56 → 102 µm over 9 layers — narrows
        # every opening by that widening in the preview's model, whatever the placement; the bead's own edge is on it)
        grow = prof.line_width_at_um(k + 1) - L
        assert _hole_width_um(kept.plan, k, hole_c) == pytest.approx(2000 * r_h - grow, abs=2.0)
    if edge == "contour":                                               # without it: the centred bead narrows it
        assert _hole_width_um(plain.plan, 0, hole_c) < 2000 * r_h - 0.8 * prof.line_width_um
        assert kept.classify_counts["edge_keep_open"] == n


def test_keep_open_reaches_the_slicer_as_a_per_layer_list_or_dict(p300):
    hole = Point(0, 0).buffer(0.06, quad_segs=32)
    part = box(-0.3, -0.3, 0.3, 0.3).difference(hole)
    for ko in ([hole] * 3, {0: hole, 1: hole, 2: hole}):
        r = slice_sections(_stack([part] * 3, meta={"keep_open": ko}), p300, edge="contour")
        assert r.classify_counts["edge_keep_open"] == 3


def test_edge_outline_keeps_the_beads_out_of_the_hole():
    """An inset outline's beads stay inside the section (so a kept-open space next to it needs nothing more); where a
    wall to the outside is thinner than one line ("partial") they stand out on the outside, never into the hole."""
    lw = 0.055
    hole = Point(0, 0).buffer(0.0536, quad_segs=32)
    thick = box(-0.3, -0.2, 0.3, 0.3).difference(hole)
    q, how = edge_outline(thick, lw, True, keep=hole)
    assert how == "inset"
    assert q.boundary.buffer(lw / 2.0, quad_segs=16).difference(thick.buffer(0.0002)).is_empty   # (8-segment arcs)
    thin = box(-0.3, -0.1, 0.3, 0.3).difference(hole)                    # a 46 µm wall below the hole
    for keep in (None, hole):
        q, how = edge_outline(thin, lw, True, keep=keep)
        assert how.split("+")[0] == "partial"
        beads = q.boundary.buffer(lw / 2.0, quad_segs=16)
        assert beads.intersection(hole.buffer(-0.0002)).is_empty
        assert not beads.difference(thin.buffer(0.0002)).is_empty        # the outside takes the extra width


# --------------------------------------------------------------------------- #
# parent P3 — traced pins
# --------------------------------------------------------------------------- #
def test_a_traced_disc_prints_solid_at_its_design_size(p300):
    """`stack.meta["traced"]`: a 77 µm pin disc is never a strut drop — outline + fill with the bead inside, so it
    prints solid at its design radius (38.6 µm by the slicer's bead model); without the entry it is a column as before."""
    n, r = 10, 0.0386
    disc = Point(0.2, 0.1).buffer(r, quad_segs=64)
    meta = {"traced": [{"k0": 0, "k1": n - 1, "xy": (0.2, 0.1), "r": r}]}
    res = slice_sections(_stack([disc] * n, meta=meta), p300)
    plan = res.plan
    assert len(plan.columns) == 0
    kinds = {pf.kind for pf in plan.paths}
    assert "outline" in kinds and kinds <= {"outline", "fill"}
    for k in range(n):
        dep = deposited_geometry(plan, k)
        far = max(math.hypot(x - 0.2, y - 0.1) for x, y in shapely.get_coordinates(dep))
        assert far <= r + 0.001                                           # ≤ 38.6 µm + 1 µm
        cov = layer_coverage(plan, k)
        assert cov.gaps.is_empty and dep.contains(Point(0.2, 0.1))       # no unsprayed core
        rim = disc.difference(dep)                                        # what is left: the polygonised rim only
        assert rim.is_empty or rim.difference(disc.exterior.buffer(0.0012)).area < 1e-9
    plain = slice_sections(_stack([disc] * n), p300).plan
    assert len(plain.columns) == 1 and not [pf for pf in plain.paths if pf.kind in ("outline", "fill")]


def test_traced_applies_only_within_its_layers_and_radius(p300):
    n = 6
    a, b = Point(0, 0).buffer(0.0386, quad_segs=64), Point(0.5, 0).buffer(0.0386, quad_segs=64)
    meta = {"traced": [{"k0": 2, "k1": 3, "xy": (0.0, 0.0), "r": 0.0386}]}
    plan = slice_sections(_stack([a.union(b)] * n, meta=meta), p300).plan
    traced_ks = {pf.k for pf in plan.paths if pf.kind == "outline"}
    assert traced_ks == {2, 3}
    on = {k for c in plan.columns for (k, x, y) in c.centers if abs(x - 0.5) < 1e-6}
    assert on == set(range(n))                                             # the other disc: a column throughout


# --------------------------------------------------------------------------- #
# E2 — one printed size for an Arc
# --------------------------------------------------------------------------- #
def test_the_preview_arc_is_the_checks_arc(p300):
    """A pin of ArcR 23.6 µm prints 77 µm across by the slicer's model: the as-printed preview (deposit and playback
    strokes), `slicer.widen`'s footprint, `slicer.support`'s drop discs, the STRUT_DROP cover, `electrode` and
    `optimize.pins.loop_pin_size` all use that one size."""
    from ajslice.model import BuildPlan, Column
    from ajslice.optimize.pins import loop_pin_size
    from ajslice.preview.coverage import deposition_sequence
    from ajslice.slicer import support as SUP
    from ajslice.slicer.classify import strut_drop_cover
    from ajslice.slicer.widen import _footprint
    d = p300.droplet_mm
    R = 0.0236
    rp = printed_arc_radius_mm(R, d)
    # v1.6 (work-package, M1 — process rule, an R15 pillar prints 55 µm): an Arc's stroke is one line (55 µm at preset
    # 300), so ArcR 23.6 µm prints 55 + 2·(23.6 − 15) = 72.2 µm, not 1.5's ArcR + droplet/2 = 77.2 µm
    assert rp == pytest.approx(R + p300.arc_stroke_mm / 2.0 - d / 2.0) and 2000 * rp == pytest.approx(72.2, abs=0.1)
    col = Column(id="P000", centers=[(k, 0.0, 0.0) for k in range(3)], radius_mm=R, base_xy=(0.0, 0.0),
                 layer_name="PILLAR_P000")
    plan = BuildPlan(name="arc", profile=p300, columns=[col], cal_box_mm=None)
    seq = [s for s in deposition_sequence(plan, 1) if s.kind == "drop"]
    assert len(seq) == 1 and seq[0].width_mm == pytest.approx(2 * rp)
    disc_area = math.pi * rp * rp
    assert deposited_geometry(plan, 1).area == pytest.approx(disc_area, rel=0.03)
    beads, _ = _footprint(plan, 1, {}, {1: [(0.0, 0.0, R)]})
    assert beads[0].area == pytest.approx(disc_area, rel=0.03)
    item = SUP._Item(fid="P000", centre=Point(0, 0), radius=R, checked=False, drop=True)
    assert SUP._drop_discs([item], d)[0].area == pytest.approx(disc_area, rel=0.03)
    # the strut cover counts the same disc: a section exactly that disc is covered in full, one a hair wider is not
    assert strut_drop_cover(Point(0, 0).buffer(rp * 0.999, quad_segs=64), 0, 0, R, d) == 1.0
    assert strut_drop_cover(Point(0, 0).buffer(rp * 1.05, quad_segs=64), 0, 0, R, d) < 1.0
    # the pin design: a column pin's printed radius is its section's ArcR + droplet / 2
    # (2026-11-09, merged with P3: a 53.6 µm hole now takes a traced circular pin — its core would be left unsprayed —
    # so the pillar case uses a 45 µm hole: printed radius 30 µm, Arc 15 µm; the traced pin prints its own disc)
    pz = loop_pin_size(p300, 0.045, 0.015)
    assert pz["column"] and pz["r_print"] == pytest.approx(printed_arc_radius_mm(pz["r_sec"], d))
    pz = loop_pin_size(p300, 0.0536, 0.015)
    assert pz["traced"] and not pz["column"] and pz["r_print"] == pytest.approx(pz["r_sec"])
    from ajslice.gui.playback import from_strokes
    ps = [s for s in from_strokes(deposition_sequence(plan, 1)) if s.kind == "drop"]
    assert ps[0].width_um == pytest.approx(2000 * rp)
