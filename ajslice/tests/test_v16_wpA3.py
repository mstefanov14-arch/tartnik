"""v1.6: a column's drop size per layer (the lattice infill fixed, with a per-layer drop size in the
classifier).

* `model.Column`: an optional `radii` {k: ArcR} and `radius_at(k)`; a column without it is today's column.
* `slicer.classify`: a column gets per-layer radii (each layer's ArcR D1's for its own section, a leaning strut by its
  narrow side) only where one ArcR would print some layer's edge more than one allowed step off that layer's section.
  A tapered post (a cone Ø110 → Ø60 µm) and a waisted one (Ø100 → Ø60 → Ø100 µm), 200 µm tall, synthetic shapes built
  here, print every layer within one step after; with one ArcR (before) they did not.
* the readers: the emitter writes each layer's Arc radius, the SUPPORT check holds each layer's printed disc, the plan
  JSON carries the radii, a reopened design shows the same build.
* `optimize.infill`: the printed radius (M1 through D1) counts in `apart_mm` and the cover rule; a strut leaving its
  post is held in the post's round disc until it is apart (the slicer prints a merged section as one Arc of its own
  width, so only a round one prints as drawn); a strut leaving the skin widens in it first; the leaves are an A/B
  checkerboard whose A's widen one step per layer.

Every rule at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°) (M3); geometry built here (ours).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from shapely.geometry import Point

from ajslice.model import Column, ProcessProfile, printed_arc_radius_for
from ajslice.optimize.contracts import SectionStack

PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _step_mm(p: ProcessProfile) -> float:
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _stack(secs, p: ProcessProfile, name: str = "Body") -> SectionStack:
    dz = p.layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=name)


def _diameters_um(shape: str, n: int) -> list:
    """Per-layer diameters (µm) of the two synthetic posts: a cone Ø110 → Ø60 and a waist Ø100 → Ø60 → Ø100."""
    t = np.linspace(0.0, 1.0, n)
    if shape == "cone":
        return list(110.0 - 50.0 * t)
    return list(60.0 + 40.0 * np.abs(2.0 * t - 1.0))


_RES: dict = {}


def _post(pre: str, shape: str):
    """(profile, per-layer design radius mm, slice result) of a post 200 µm tall (ours): the waist's widening half then
    grows 0.4–0.7 µm of radius per layer, under one step at every preset (100 µm tall it outgrew 300-NMC's 1.37 µm)."""
    key = (pre, shape)
    if key not in _RES:
        from ajslice.pipeline import slice_sections
        p = _prof(pre)
        n = int(round(0.200 / p.layer_height_mm))
        dia = _diameters_um(shape, n)
        secs = [Point(0, 0).buffer(D / 2000.0, quad_segs=32) for D in dia]
        _RES[key] = (p, [D / 2000.0 for D in dia], slice_sections(_stack(secs, p), p, name="Post"), secs)
    return _RES[key]


def _worst_edge_um(p, col, r_design, per_layer: bool) -> float:
    """The largest |printed radius − the section's radius| over the column's layers (µm): each layer's Arc (per_layer)
    or the column's one ArcR (as before)."""
    worst = 0.0
    for (k, _, _) in col.centers:
        r_arc = col.radius_at(k) if per_layer else col.radius_mm
        worst = max(worst, abs(printed_arc_radius_for(p, r_arc) - r_design[k]))
    return worst * 1000.0


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
def test_a_column_without_radii_is_todays_column():
    c = Column(id="P000", centers=[(0, 0.0, 0.0), (1, 0.0, 0.0), (2, 0.0, 0.0)], radius_mm=0.015)
    assert c.radii == {} and [c.radius_at(k) for k in range(3)] == [0.015] * 3 and c.max_radius_mm == 0.015
    c2 = Column(id="P001", centers=[(0, 0.0, 0.0), (1, 0.0, 0.0)], radius_mm=0.02, radii={1: 0.03})
    assert (c2.radius_at(0), c2.radius_at(1), c2.max_radius_mm) == (0.02, 0.03, 0.03)
    del c2.__dict__["radii"]                                 # (a column pickled before)
    assert c2.radius_at(1) == 0.02 and c2.max_radius_mm == 0.02


# --------------------------------------------------------------------------- #
# the classifier: only where one ArcR misprints a layer by more than one step
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_a_straight_post_gets_no_per_layer_radii(pre):
    from ajslice.pipeline import slice_sections
    p = _prof(pre)
    secs = [Point(0, 0).buffer(0.040, quad_segs=32)] * 40
    res = slice_sections(_stack(secs, p), p, name="Post")
    assert len(res.plan.columns) == 1
    assert res.plan.columns[0].radii == {}


@pytest.mark.parametrize("shape", ["cone", "waist"])
@pytest.mark.parametrize("pre", PRESETS)
def test_a_tapered_post_prints_every_layer_within_one_step(pre, shape):
    p, r_design, res, _ = _post(pre, shape)
    L_um = _step_mm(p) * 1000.0
    cols = res.plan.columns
    assert len(cols) == 1, [c.id for c in cols]
    c = cols[0]
    assert c.radii, "the taper should get per-layer radii"
    before = _worst_edge_um(p, c, r_design, per_layer=False)
    after = _worst_edge_um(p, c, r_design, per_layer=True)
    assert before > L_um, (before, L_um)                     # one ArcR: some layer prints off by more than a step
    assert after <= L_um + 1e-6, (after, L_um)                # (ours: 0.0–0.3 µm, the polygons' facets)
    assert not [f for f in res.plan.flags if f.severity.value == "fail"]
    # the per-layer radii stay inside D1's clamp [d/2, 3d/2]
    d = p.droplet_mm
    assert all(d / 2 - 1e-12 <= r <= 1.5 * d + 1e-12 for r in c.radii.values())


@pytest.mark.parametrize("pre", PRESETS)
def test_the_support_check_holds_each_layers_drop(pre):
    """The cone narrows: each layer's drop rests on the wider one below (0 SUPPORT flags); the waist widens again by
    0.4 µm of radius per layer at 300, 0.7 µm at 300-NMC (less than one step): no SUPPORT FAIL either."""
    for shape in ("cone", "waist"):
        _, _, res, _ = _post(pre, shape)
        sup = [f for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == "fail"]
        assert sup == [], (shape, [(f.k, f.message) for f in sup[:3]])


# --------------------------------------------------------------------------- #
# the readers
# --------------------------------------------------------------------------- #
def test_the_emitter_writes_each_layers_arc_radius(tmp_path):
    from ajslice.lisp.emit import _f, arc_radius_mm, drawn_arc_radii, emit_lisp
    p, r_design, res, _ = _post("300", "cone")
    plan = res.plan
    plan.name = "WPA3_CONE"
    c = plan.columns[0]
    lo, hi = drawn_arc_radii(plan)
    rs = [c.radius_at(k) for (k, _, _) in c.centers]
    assert (lo, hi) == (min(rs), max(rs)) and hi - lo > 0.02
    assert [arc_radius_mm(plan, c, None, k) for (k, _, _) in c.centers] == rs
    w = emit_lisp(plan, tmp_path)
    text = w.path.read_text()
    for k in (c.centers[0][0], c.centers[-1][0]):
        assert f"(cons 40 {_f(c.radius_at(k))})" in text, k


def test_the_plan_json_carries_the_radii_and_a_reopened_design_shows_the_same_build():
    from ajslice.optimize.candidates import plan_reopen_check
    from ajslice.ui._helpers import plan_to_json
    p, _, res, secs = _post("300", "cone")
    doc = json.loads(plan_to_json(res.plan))
    cols = doc["columns"] if isinstance(doc, dict) and "columns" in doc else doc["plan"]["columns"]
    c = res.plan.columns[0]
    assert {int(k): v for k, v in cols[0]["radii"].items()} == pytest.approx(c.radii)
    why, rec = plan_reopen_check(_stack(secs, p, "Post"), res, p)
    assert why is None, why


# --------------------------------------------------------------------------- #
# optimize.infill: printed radius in apart / cover; the switch; the A/B leaf field
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_apart_and_the_cover_rule_count_the_printed_radius(pre):
    from ajslice.optimize import infill as I
    p = _prof(pre)
    r_d, r_p = I.strut_radii(p)
    assert r_p == pytest.approx(p.line_width_mm / 2.0)        # a one-drop strut prints one line (M1)
    assert I.apart_mm(p, r_d) == pytest.approx(2 * r_p + I.APART_GAP_MM)
    L = _step_mm(p)
    for rho in (0.10, 0.15, 0.20, 0.30):
        a = I.solve_infill_width("node", rho, p)["a_mm"]
        qf, phi = I.post_grid("node")
        plan = I.closing_plan(qf * a, phi, p, r_d, I.infill_step(p))
        assert plan is not None
        assert plan["residual"] <= I.COVER_STEP_SHARE * L + 1e-12
        for kind, qq, _phi, m in plan["splits"]:
            assert qq / (2 * math.sqrt(2)) >= I.apart_mm(p, r_d) - 1e-12
        prev = plan["r_b"]
        for rr in plan["radii"]:                              # one step of printed radius per layer at most
            assert rr - prev <= L + 1e-12
            prev = rr


def test_a_strut_leaving_its_post_is_held_in_the_posts_round_disc():
    """While a strut is within `apart` of the post it leaves, the post's section is one round disc holding the strut's
    printed disc (the slicer prints it as drawn); beyond, the strut is its own sub-line disc. A strut drop in the skin
    takes its printed disc there, so one that leaves the skin prints inside what the layer below printed."""
    from shapely.geometry import box
    from ajslice.optimize import infill as I
    p = _prof("300")
    r_d, r_p = I.strut_radii(p)
    apart = I.apart_mm(p, r_d)
    # rows (k, x, y, column, design radius, post?)
    D = np.array([[5, 0.0, 0.0, 0, r_d, 1],               # the post
                  [5, 0.020, 0.0, 1, r_d, 0],             # a strut leaving it, 20 µm out
                  [5, -0.060, 0.0, 2, r_d, 0],            # one 60 µm out (≥ apart, 57 µm): its own disc
                  [1, 0.300, 0.0, 3, r_d, 0], [2, 0.298, 0.0, 3, r_d, 0], [3, 0.296, 0.0, 3, r_d, 0],
                  [4, 0.220, 0.0, 3, r_d, 0]])            # a strut in the skin (x ≥ 0.25) that leaves it on layer 4
    RP = I.printed_radius(p, D[:, 4])
    start = {1: (0.0, 0.0), 2: (0.0, 0.0), 3: (0.5, 0.0)}
    wall = box(-1.0, -1.0, 1.0, 1.0).difference(box(-0.31, -0.31, 0.31, 0.31))
    solid = [wall.union(box(0.25, -0.05, 0.31, 0.05))] * 10
    R, n_blob, n_skin, n_short = I._section_discs(D, RP, start, solid, 10, apart, I.APART_GAP_MM)
    assert R[0] == pytest.approx(0.020 + r_p) and R[1] == 0.0 and R[2] == pytest.approx(r_d)
    assert n_blob == 1
    assert list(R[3:7]) == pytest.approx([r_p, r_p, r_p, r_d])
    assert n_skin == 3 and n_short == 0
    # a strut ARRIVING at the post ends short of it (33.5 µm at 300): no merged section the slicer would print as one
    # disc of its width
    short = I.arrive_short_mm(p, r_d)
    assert short == pytest.approx(max(2 * r_d * I.DISC_POLY_SCALE + I.APART_GAP_MM, p.droplet_mm + I.TRACK_MARGIN_MM))
    D2 = np.array([[5, 0.0, 0.0, 0, r_d, 1], [5, 0.0, 0.030, 4, r_d, 0], [5, 0.0, -0.040, 5, r_d, 0]])
    R2, _, _, n_short = I._section_discs(D2, I.printed_radius(p, D2[:, 4]), {}, [None] * 10, 10, apart,
                                         I.APART_GAP_MM, {4: (0.0, 0.0), 5: (0.0, 0.0)}, short)
    assert list(R2) == pytest.approx([r_d, 0.0, r_d]) and n_short == 1


def test_the_cavitys_corners_are_rounded_wider_than_a_posts_disc():
    from shapely.geometry import box
    from ajslice.optimize import infill as I
    p = _prof("300-LFP")
    rc = I.cavity_corner_mm(p)
    r_d, r_p = I.strut_radii(p)
    assert rc == pytest.approx(I.apart_mm(p, r_d) + r_p + I.APART_GAP_MM)     # the widest post disc + the gap
    g = I._open(box(-0.3, -0.3, 0.3, 0.3), rc)
    # the corner point is gone by (√2 − 1) rc; the sides stay
    assert g.distance(Point(0.3, 0.3)) == pytest.approx((math.sqrt(2) - 1) * rc, rel=1e-3)
    assert g.contains(Point(0.299, 0.0)) and g.area < 0.36


@pytest.mark.parametrize("pre", PRESETS)
def test_the_leaf_field_leaves_no_more_than_the_cover_share_open(pre):
    from ajslice.optimize import infill as I
    p = _prof(pre)
    r_d, r_p = I.strut_radii(p)
    L = _step_mm(p)
    f = I.leaf_field(0.0978, p, r_d)
    assert f["r_b"] == pytest.approx(r_p)
    s = I.DISC_POLY_SCALE
    assert f["cap"] * s + r_d * s + I.APART_GAP_MM == pytest.approx(0.0978)    # A's apart from B's by the gap
    assert f["residual"] <= I.COVER_STEP_SHARE * L
    # a pitch too fine for an A to widen past a B and too coarse for one line to cover: refused by the plan
    assert I.leaf_field(0.0489, p, r_d)["residual"] > I.COVER_STEP_SHARE * L
