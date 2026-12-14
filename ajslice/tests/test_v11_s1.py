"""v1.1 fix round 2: thin walls of a WIDER section print.

Benchy's hull side walls (≈ 20 µm at 500 µm) are joined to the wide bow / stern section of their layer: no separate
contour, so the min-trace filter and widening never saw them, and the fill outline set half a line inside the contour
left them without any path.  `slicer.widen.find_thin_walls` (after classify) prints each as ONE trace along its middle
with widening on, and the layer says they are skipped (WARN SUBTRACE, with their width) with it off.

SYNTHETIC fixtures only: a hull-like part — a solid floor, then two curved side walls (0.4 / 0.7 × the line width),
open at the top and at the stern, joined to a wider bow block with a hawse hole (the hole makes the fill outline sit
inside the contour, as on Benchy)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib
import re

import numpy as np
import pytest
import shapely
import trimesh
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from ajslice import pipeline
from ajslice.model import ProcessProfile
from ajslice.rules.constraints import _path_geom
from ajslice.slicer import widen as W

from ._extrude import extrude

FLOOR_MM, WALL_MM = 0.010, 0.020          # 5 floor layers, 10 wall layers at 2 µm


@pytest.fixture(scope="module")
def prof():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)


def hull_parts(t_mm: float):
    """(top section, side walls) of the SYNTHETIC hull: an elliptical outline 500 × 300 µm; the side walls are its
    rim, t_mm thick, cut open at the stern; the bow block (x ≥ 0) is solid with a Ø40 µm hawse hole."""
    outer = affinity.scale(Point(0, 0).buffer(1.0, 64), 0.25, 0.15)
    rim = outer.difference(outer.buffer(-t_mm, 32)).intersection(box(-0.15, -1, 1, 1))
    bow = outer.intersection(box(0.0, -1, 1, 1)).difference(Point(0.12, 0).buffer(0.02, 32))
    walls = rim.intersection(box(-1, -1, 0.0, 1))
    return unary_union([rim, bow]), walls, outer


def hull_mesh(t_mm: float):
    top, _, outer = hull_parts(t_mm)
    up = extrude(top, WALL_MM)
    up.apply_translation([0.0, 0.0, FLOOR_MM])
    return trimesh.util.concatenate([extrude(outer, FLOOR_MM), up])


def beads(plan, k, keep=lambda pf: True):
    lw = plan.profile.line_width_mm
    g = [_path_geom(pf).buffer(lw / 2.0, quad_segs=8) for pf in plan.paths if pf.k == k and keep(pf)]
    g += [Point(x, y).buffer(c.radius_mm + plan.profile.droplet_mm / 2.0, quad_segs=8)
          for c in plan.columns for (kk, x, y) in c.centers if kk == k]
    return unary_union(g) if g else Polygon()


def wall_layers(plan):
    return [L for L in plan.layers if L.z_mm > FLOOR_MM + 1e-9]


_CACHE: dict = {}


def run(prof, frac: float, thin: str):
    key = (frac, thin)
    if key not in _CACHE:
        _CACHE[key] = pipeline.slice_mesh_obj(hull_mesh(frac * prof.line_width_mm), prof, thin=thin, workers=1)
    return _CACHE[key]


# --------------------------------------------------------------------------- widening on
@pytest.mark.parametrize("frac", [0.4, 0.7])
def test_thin_hull_walls_print_one_trace_along_their_middle(prof, frac):
    t = frac * prof.line_width_mm
    res = run(prof, frac, "widen")
    plan = res.plan
    _, walls, _ = hull_parts(t)
    ks = [L.k for L in wall_layers(plan)]
    assert len(ks) == 10
    for k in ks:
        new = [pf for pf in plan.paths if pf.k == k and pf.id.startswith("N")]
        assert len(new) == 2 and all(pf.kind == "wall" for pf in new)         # one trace per side wall
        for pf in new:                                                        # along the wall's middle
            assert walls.buffer(1e-6).contains(LineString(pf.vertices))
        # the printed footprint covers the walls now (but the corners of their cut ends, which a centreline does not
        # reach); without the new traces it did not (the defect)
        left = walls.difference(beads(plan, k))
        assert left.area < 0.05 * walls.area
        assert all(q.area < 0.5 * prof.line_width_mm ** 2 for q in shapely.get_parts(left))
        assert walls.difference(beads(plan, k, lambda pf: not pf.id.startswith("N"))).area > 0.7 * walls.area
        # the whole layer: the design is printed except bead corners
        d = unary_union(plan.layers[k].polygons)
        assert d.difference(beads(plan, k)).area < 0.02 * d.area
        info = [f for f in plan.flags if f.k == k and f.code == "WIDENED"]
        assert len(info) == 1 and "thin wall(s) of a wider section" in info[0].message
        assert not [f for f in plan.flags if f.k == k and f.code == "SUBTRACE"]
    w = res.summary()["widened"]
    assert w["thin_walls"] == 20 and w["thin_wall_layers"] == 10 and w["thin_wall_paths"] == 20
    assert 0.8 * t * 1000 < w["thin_wall_min_width_um"] <= w["thin_wall_max_width_um"] < 1.05 * t * 1000
    assert any("thin wall(s) of wider sections on 10 layer(s)" in n and "ONE 55 µm trace" in n for n in res.notes)
    assert any(h.startswith("thin walls: 20 wall(s)") for h in plan.extra_header)


@pytest.mark.parametrize("frac", [0.4, 0.7])
def test_the_existing_paths_stay_as_they_are(prof, frac):
    """Only the walls' traces are added: every other path is the one widening-off prints (classify unchanged)."""
    on, off = run(prof, frac, "widen").plan, run(prof, frac, "drop").plan
    old = [(pf.k, pf.id, pf.kind, pf.closed, tuple(pf.vertices)) for pf in on.paths if not pf.id.startswith("N")]
    assert old == [(pf.k, pf.id, pf.kind, pf.closed, tuple(pf.vertices)) for pf in off.paths]
    assert len(on.paths) == len(off.paths) + 20


# --------------------------------------------------------------------------- widening off
@pytest.mark.parametrize("frac", [0.4, 0.7])
def test_widening_off_says_the_thin_walls_are_skipped_and_how_wide(prof, frac):
    from ajslice.ui import _helpers as H
    t_um = frac * prof.line_width_um
    res = run(prof, frac, "drop")
    plan = res.plan
    assert not [pf for pf in plan.paths if pf.id.startswith("N")]
    st = res.layer_status()
    for L in wall_layers(plan):
        warn = [f for f in plan.flags if f.k == L.k and f.code == "SUBTRACE"]
        assert len(warn) == 1 and warn[0].severity.value == "warn" and warn[0].xy_mm is not None
        m = warn[0].message
        assert "2 thin wall(s) of a wider section" in m and "SKIPPED" in m and "widening is off" in m
        w = float(re.search(r"≈(\d+) µm wide", m).group(1))
        assert 0.8 * t_um < w < 1.05 * t_um
        assert str(st[L.k].severity) == "warn" and "SUBTRACE" in st[L.k].codes        # the layer says so
        assert warn[0] in H.layer_flags(plan, L.k)                                     # the inspector lists it
    assert res.summary()["widened"]["thin_walls"] == 20
    assert any("SKIPPED" in n and "widening is off" in n for n in res.notes)


# --------------------------------------------------------------------------- no silent loss
def _unflagged_losses(res, min_um2=2000.0):
    """Layers whose design has an unprinted piece ≥ min_um2 (not a bead corner) and no WARN / FAIL saying so."""
    plan = res.plan
    out = []
    for L in plan.layers:
        if not L.polygons:
            continue
        miss = unary_union(L.polygons).difference(beads(plan, L.k))
        big = [q for q in shapely.get_parts(miss) if q.area * 1e6 >= min_um2]
        if big and not [f for f in plan.flags if f.k == L.k and f.severity.value in ("warn", "fail")
                        and f.code in ("SUBTRACE", "DROPPED")]:
            out.append(L.k)
    return out


@pytest.mark.parametrize("thin", ["widen", "drop"])
def test_no_layer_loses_a_wall_without_a_flag(prof, thin):
    for frac in (0.4, 0.7):
        assert _unflagged_losses(run(prof, frac, thin)) == []


def test_a_wall_with_no_centreline_is_flagged_not_lost_silently(prof, monkeypatch):
    """If the medial-axis search finds no centreline, the wall is NOT printed — and its layer says so, with area and
    place (WARN SUBTRACE)."""
    C = importlib.import_module("ajslice.slicer.classify")
    real = C.wall_centrelines
    monkeypatch.setattr(C, "wall_centrelines",
                        lambda poly, *a, **kw: [] if poly.centroid.x < 0.0 else real(poly, *a, **kw))
    res = pipeline.slice_mesh_obj(hull_mesh(0.4 * prof.line_width_mm), prof, workers=1)
    plan = res.plan
    assert not [pf for pf in plan.paths if pf.id.startswith("N")]
    for L in wall_layers(plan):
        lost = [f for f in plan.flags if f.k == L.k and f.code == "SUBTRACE"]
        assert len(lost) == 1 and "have no centreline to trace and are NOT printed" in lost[0].message
        assert re.search(r"[\d,]+ µm²", lost[0].message) and lost[0].xy_mm[0] < 0.0
    assert res.summary()["widened"]["thin_walls_lost"] == 20
    assert _unflagged_losses(res) == []


def test_a_sub_trace_contour_the_fast_engine_cannot_rebuild_is_flagged(prof, monkeypatch):
    """`apply_widen`'s `unrecovered` (a prefiltered loop no polygon came back for) was only a note: v1.1 flags its layer
    with the area and the place."""
    S = importlib.import_module("ajslice.slicer.slice")
    real = S._assemble
    pin_xy = (0.3, 0.0)

    def broken(vertices, edges):
        v = vertices[np.unique(edges)]
        if len(v) and np.all(np.hypot(v[:, 0] - pin_xy[0], v[:, 1] - pin_xy[1]) < 0.01):
            raise ValueError("synthetic assembly failure")
        return real(vertices, edges)
    monkeypatch.setattr(S, "_assemble", broken)
    pad = extrude(box(0.0, -0.1, 0.2, 0.1), 0.006)
    pin = extrude(Point(*pin_xy).buffer(0.005, 16), 0.006)                     # Ø10 µm: far below the 30 µm min trace
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate([pad, pin]), prof, workers=1, center_xy=False)
    assert res.summary()["widened"]["unrecovered"] == res.plan.n_layers == 3
    for L in res.plan.layers:
        f = [f for f in res.plan.flags if f.k == L.k and f.code == "SUBTRACE"]
        assert len(f) == 1 and f[0].severity.value == "warn"
        assert "could not be rebuilt" in f[0].message and "NOT printed" in f[0].message
        assert re.search(r"near \(300, -?0\) µm", f[0].message) and f[0].xy_mm == pytest.approx(pin_xy, abs=1e-3)
        assert re.search(r"≈7\d µm²", f[0].message)                         # π · 5² ≈ 78 µm²


# --------------------------------------------------------------------------- what is NOT a thin wall
@pytest.mark.parametrize("name", ["square", "tip30", "tip20", "lens", "star"])
def test_bead_corners_and_edge_strips_get_no_trace(prof, name):
    """Inset fill outlines leave rounded corners (a wedge at any angle) and, at a rounded tip, a strip along the bead:
    the print's own resolution — no extra trace, no flag."""
    def tri(deg, length):
        h = length * np.tan(np.radians(deg / 2.0))
        return Polygon([(0, 0), (length, h), (length, -h)])
    star = Polygon([((0.25 if i % 2 == 0 else 0.11) * np.cos(np.pi * i / 5),
                     (0.25 if i % 2 == 0 else 0.11) * np.sin(np.pi * i / 5)) for i in range(10)])
    g = {"square": box(0, 0, 0.3, 0.3).difference(Point(0.15, 0.15).buffer(0.04, 32)),
         "tip30": tri(30, 0.5).difference(Point(0.38, 0).buffer(0.03, 32)),
         "tip20": tri(20, 0.6).difference(Point(0.5, 0).buffer(0.03, 32)),
         "lens": affinity.scale(Point(0, 0).buffer(1, 64), 0.3, 0.1).difference(Point(0, 0).buffer(0.03, 32)),
         "star": star.difference(Point(0, 0).buffer(0.03, 32))}[name]
    res = pipeline.slice_mesh_obj(extrude(g, 0.006), prof, workers=1)
    assert "thin_walls" not in res.summary()["widened"]
    assert not [pf for pf in res.plan.paths if pf.id.startswith("N")]
    assert not [f for f in res.plan.flags if f.code == "SUBTRACE" and f.k is not None]


def test_a_leaning_strut_stays_one_drop_per_layer():
    """A strut's drop column is its print (classify R1, blind b04): the long section of a 10° strut, wider than its
    drop, gets no thin-wall trace and no flag."""
    from .blind import _bt
    res = _bt.run_pipeline(_bt.tilted_cylinder(10, d_um=40, h_um=40, sections=96))
    assert len(res.plan.columns) == 1 and not res.plan.paths
    assert "thin_walls" not in res.summary()["widened"]
    assert not [f for f in res.plan.flags if f.code == "SUBTRACE" and f.k is not None]


def test_strip_width_is_exact_for_a_strip():
    assert W.strip_width(box(0, 0, 0.3, 0.02)) == pytest.approx(0.02)
    arc = Point(0, 0).buffer(0.2, 64).difference(Point(0, 0).buffer(0.18, 64)).intersection(box(0, 0, 1, 1))
    assert W.strip_width(arc) == pytest.approx(0.02, rel=0.02)
    disc = Point(0, 0).buffer(0.01, 32)
    assert W.strip_width(disc) == pytest.approx(2 * disc.area / disc.length)


# --------------------------------------------------------------------------- follow-ups (2026-11-03)
def test_the_verdict_lines_name_the_thin_walls(prof):
    """The app's verdict lines (`ui._helpers.widen_lines`) give the count, the layers and the width range."""
    from ajslice.ui import _helpers as H
    lw = f"{prof.line_width_mm * 1000:g} µm"
    wd = {"thin_walls": 4, "thin_wall_layers": 3, "thin_wall_paths": 4,
          "thin_wall_min_width_um": 17.2, "thin_wall_max_width_um": 18.4}
    on = [ln for ln in H.widen_lines({"thin_features": "widen", "widened": wd}, prof) if "thin wall" in ln]
    assert len(on) == 1
    assert "4 thin wall(s) of wider sections" in on[0] and "on 3 layer(s)" in on[0] and "(≈17–18 µm wide)" in on[0]
    assert f"print as one {lw} trace along their middle" in on[0]
    off = [ln for ln in H.widen_lines({"thin_features": "drop", "widened": wd}, prof) if "thin wall" in ln]
    assert len(off) == 1 and "skipped" in off[0] and "not printed (widening is off)" in off[0]
    assert "print as one" not in off[0] and off[0].startswith(":orange[")
    for frac in (0.4, 0.7):                       # the real summary of the synthetic hull
        s = run(prof, frac, "widen").summary()
        ln = [x for x in H.widen_lines(s, prof) if "thin wall" in x]
        assert len(ln) == 1 and f"{s['widened']['thin_walls']:,} thin wall(s) of wider sections" in ln[0]
        assert re.search(r"\(≈\d+(–\d+)? µm wide\)", ln[0])


def test_the_verdict_lines_say_when_thin_walls_are_lost(prof, monkeypatch):
    from ajslice.ui import _helpers as H
    wd = {"thin_walls_lost": 2, "thin_walls_lost_area_mm2": 0.0005}
    ln = [x for x in H.widen_lines({"thin_features": "widen", "widened": wd}, prof) if "thin wall" in x]
    assert len(ln) == 1 and "2 thin wall(s) of wider sections not printed" in ln[0] and "500 µm²" in ln[0]
    assert "no centreline to trace" in ln[0]
    assert not [x for x in H.widen_lines({"thin_features": "widen", "widened": {"thin_walls_lost": 0}}, prof)
                if "thin wall" in x]
    C = importlib.import_module("ajslice.slicer.classify")
    real = C.wall_centrelines
    monkeypatch.setattr(C, "wall_centrelines",
                        lambda poly, *a, **kw: [] if poly.centroid.x < 0.0 else real(poly, *a, **kw))
    s = pipeline.slice_mesh_obj(hull_mesh(0.4 * prof.line_width_mm), prof, workers=1).summary()
    ln = [x for x in H.widen_lines(s, prof) if "not printed" in x and "thin wall" in x]
    assert len(ln) == 1 and "20 thin wall(s) of wider sections not printed" in ln[0]


def test_a_design_gap_is_a_slot_not_a_corner_joint():
    """`_design_gap`: two centrelines of ONE section across a slot of it are within the clearance; the trace of a branch
    and the outline of the body it leaves from are one deposit at the branch's root (Benchy: 164 such corner pairs)."""
    hw, clr, step, eps = 0.0275, 0.060, 0.0075, 1e-4
    slot = box(-0.06, 0.0, 0.3, 0.3).difference(box(-0.038, 0.0, 0.0, 0.278))   # an arm folded back along the body
    arm = LineString([(-0.049, 0.02), (-0.049, 0.289)])
    body = LineString([(0.0275, 0.0275), (0.0275, 0.2725)])                    # the body's inset outline, one side
    g = W._design_gap(arm, body, slot, hw, hw, clr, step, eps)
    assert g == pytest.approx(0.0765 - 2 * hw, abs=1e-3)
    corner = box(0.0, 0.0, 0.3, 0.3).union(box(-0.3, 0.2, 0.0, 0.222))           # an arm leaving the body's side
    trace = LineString([(-0.29, 0.211), (-0.005, 0.211)])
    outline = LineString([(0.0275, 0.0275), (0.0275, 0.2725), (0.2725, 0.2725)])
    assert W._design_gap(trace, outline, corner, hw, hw, clr, step, eps) is None


def _clearance_part(prof, g, thin="widen"):
    from ajslice.rules.constraints import check_path_clearance
    res = pipeline.slice_mesh_obj(extrude(g, 0.006), prof, workers=1, center_xy=False, thin=thin)
    cl = [f for f in res.plan.flags if f.code == "CLEARANCE"]
    return res, cl, check_path_clearance(res.plan)


def _block_and_arm(prof):
    t = 0.4 * prof.line_width_mm
    block = box(0.0, 0.0, 0.3, 0.3).difference(Point(0.15, 0.15).buffer(0.03, 32))   # a hole: the outline is inset
    return block, box(-0.3, 0.2, 0.0, 0.2 + t), t


def test_a_thin_wall_trace_too_close_to_another_part_gets_a_clearance_warning(prof):
    """A traced arm of a section with outlines is NOT seen by the path CLEARANCE check (a feature with outlines is
    checked by its outlines): a separate wall 25 µm from the arm's trace, far from the outline, got no flag (Benchy at
    500 µm: hull arms 14–33 µm from the cabin's walls).  `thin_wall_clearance_flags` gives it the check's own WARN."""
    block, arm, t = _block_and_arm(prof)
    yc = 0.2 + t / 2.0 - 0.080                    # centreline distance 80 µm → edge gap 25 µm < 60 µm
    g = unary_union([block, arm]).union(box(-0.30, yc - 0.02, -0.12, yc + 0.02))
    res, cl, alone = _clearance_part(prof, g)
    assert [pf for pf in res.plan.paths if pf.id.startswith("N")]
    assert not [f for f in alone if any(i.startswith("N") for i in f.feature_ids)]          # the gap it closes
    mine = [f for f in cl if any(i.startswith("N") for i in f.feature_ids)]
    assert len(mine) == 1 and mine[0].severity.name == "WARN"
    m = re.match(r"^(N0_\d+_\d+)–(W0_\d+_\d+): path–path edge gap (\d+) µm < 60 µm at k=0 \(overspray fuse risk\); "
                 r"closest \d+ µm at k=\d+, on 3 layer\(s\) k=0–2 \(edge gap \(ours\): bead = line width 55 µm, "
                 r"pillar = its printed drop\)$", mine[0].message)          # v1.6 (was "pillar = arc radius")
    assert m and 20 <= int(m.group(3)) <= 30 and mine[0].feature_ids == (m.group(1), m.group(2))
    assert mine[0].k == 0 and mine[0].xy_mm[0] < -0.12
    _, cl_off, _ = _clearance_part(prof, g, thin="drop")                    # widening off: no trace, no flag
    assert not [f for f in cl_off if any(i.startswith("N") for i in f.feature_ids)]


def test_a_pair_the_clearance_check_already_flags_is_not_flagged_twice(prof):
    """The same wall running on to the block: its outline is within the clearance too, the path check flags the pair
    (O–W), and the thin-wall check leaves it to that one."""
    block, arm, t = _block_and_arm(prof)
    yc = 0.2 + t / 2.0 - 0.080
    res, cl, alone = _clearance_part(prof, unary_union([block, arm]).union(box(-0.30, yc - 0.02, -0.035, yc + 0.02)))
    assert [pf for pf in res.plan.paths if pf.id.startswith("N")]
    assert len(alone) == 1 and len(cl) == 1 and cl[0].message == alone[0].message
    assert not [f for f in cl if any(i.startswith("N") for i in f.feature_ids)]


def test_a_thin_wall_trace_across_a_slot_of_its_own_section_gets_a_clearance_warning(prof):
    """An arm folded back along its own block: one feature, so the path check never compares them; across the 38 µm
    slot the trace's bead is 22 µm from the outline's → one WARN for the trace (its closest path).  Where the arm
    leaves the block (the root) they are one deposit: no flag there."""
    block, _, t = _block_and_arm(prof)
    fold = unary_union([box(-0.06, 0.3 - t, 0.0, 0.3), box(-0.06, 0.05, -0.06 + t, 0.3)])
    res, cl, alone = _clearance_part(prof, unary_union([block, fold]))
    assert not alone
    assert len(cl) == 1 and cl[0].severity.name == "WARN"
    assert re.match(r"^N0_0_0–O0_0: path–path edge gap (2[0-4]) µm < 60 µm at k=0 \(overspray fuse risk\); .*"
                    r"on 3 layer\(s\) k=0–2 ", cl[0].message)
    _, cl_off, _ = _clearance_part(prof, unary_union([block, fold]), thin="drop")
    assert not cl_off
