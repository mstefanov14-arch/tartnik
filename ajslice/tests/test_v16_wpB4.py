"""
v1.6 (2026-11-10) — a leaning strut's drop cover is judged on its TRUE section. , asked after
found that the tilt correction let any leaning section skip D1's cover limit (a '+' leaning 75° printed one drop a
layer covering 65 % of it): "Check the true section".

A leaning section is a strut only if its one drop — D1's ArcR from its true width, its printed radius by M1 — covers at
least `STRUT_DROP_COVER_MIN` (75 %) of its TRUE section: the section cut square to the strut's axis, i.e. the sliced
section compressed by sin(lean) along the drift (`classify._true_section`, as `_untilt` does for the aspect).  A leaning
'+' or L therefore prints as a wall / fill, like the upright one.  The STRUT_DROP WARN still measures the sliced section,
so a round strut keeps it where the lean stretches its section past the drop: cover = sin(lean), under 75 % below about
48.6° (ours) — which only preset 300 (40°) prints.

SYNTHETIC shapes only: layer sections built here (the classifier) and the committed `fixtures/synthetic` meshes.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib
import math

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from ajslice.model import ProcessProfile, SliceLayer, printed_arc_radius_for
from ajslice.pipeline import slice_stl
from ajslice.preview.coverage import bead_width_mm, deposited_geometry
from ajslice.review import review

C = importlib.import_module("ajslice.slicer.classify")       # (the package re-exports the function under that name)
PRESETS = ("300", "300-LFP", "300-NMC")
N = 20                                                       # layers in a stack built here

# true sections (mm), each ≤ the 115 µm one Arc prints to size by area, its drop landing on it (ours):
PLUS = unary_union([box(-0.075, -0.017, 0.075, 0.017), box(-0.017, -0.075, 0.017, 0.075)])   # Ø 107.3 µm; 67 %
ELL = Polygon([(0, 0), (0.12, 0), (0.12, 0.05), (0.05, 0.05), (0.05, 0.12), (0, 0.12)])       # Ø 110.0 µm; 72 %
ROUND = Point(0, 0).buffer(0.045, quad_segs=32)                                                  # Ø 90 µm; 100 %


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)
    return ProcessProfile.from_nozzle(name)


def _sliced(true_sec, lean_deg: float, along_deg: float = 0.0):
    """A horizontal cut through a prism of section `true_sec` leaning `lean_deg` from the substrate toward `along_deg`:
    the true section stretched by 1 / sin(lean) along the lean (about its centroid)."""
    c = true_sec.centroid
    g = affinity.rotate(true_sec, -along_deg, origin=c)
    g = affinity.scale(g, 1.0 / math.sin(math.radians(lean_deg)), 1.0, origin=c)
    return affinity.rotate(g, along_deg, origin=c)


def _stack(true_sec, lean_deg: float, p: ProcessProfile, along_deg: float = 0.0, n: int = N) -> list[SliceLayer]:
    """n layers of that strut: the section shifted z·cot(lean) toward `along_deg` at z = (k + ½)·h."""
    g = _sliced(true_sec, lean_deg, along_deg) if lean_deg < 90.0 else true_sec
    cot = 0.0 if lean_deg >= 90.0 else 1.0 / math.tan(math.radians(lean_deg))
    a = math.radians(along_deg)
    out = []
    for k in range(n):
        z = (k + 0.5) * p.layer_height_mm
        out.append(SliceLayer(k=k, z_mm=z, polygons=[affinity.translate(g, z * cot * math.cos(a),
                                                                        z * cot * math.sin(a))]))
    return out


def _true_cover(true_sec, p: ProcessProfile) -> float:
    """What the rule measures: the drop for the true width (D1, M1) at the centroid over the true section."""
    c = true_sec.centroid
    w = 2.0 * math.sqrt(true_sec.area / math.pi)
    return C.strut_drop_cover(true_sec, c.x, c.y, C.strut_arc_radius_mm(p, w), p.droplet_mm, p.arc_stroke_mm)


# --------------------------------------------------------------------------- #
# the true section
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lean", [30.0, 45.0, 60.0, 75.0])
@pytest.mark.parametrize("along", [0.0, 35.0, 90.0])
def test_the_true_section_is_the_cut_square_to_the_axis(lean, along):
    """`_true_section` undoes the lean's stretch: a round strut's sliced ellipse gives back its circle, a '+' its '+',
    the centroid (where the drop goes) unmoved, in any direction of lean."""
    for true_sec in (ROUND, PLUS):
        s = C._measure(_sliced(true_sec, lean, along))
        cot = 1.0 / math.tan(math.radians(lean))
        t = C._true_section(s, cot * math.cos(math.radians(along)), cot * math.sin(math.radians(along)))
        assert (t.cx, t.cy) == (s.cx, s.cy)
        assert t.poly.centroid.distance(Point(s.cx, s.cy)) < 1e-12
        assert t.poly.area == pytest.approx(true_sec.area, rel=1e-9)
        back = affinity.rotate(t.poly, along, origin=(s.cx, s.cy))            # (the true section comes turned)
        moved = affinity.translate(true_sec, s.cx - true_sec.centroid.x, s.cy - true_sec.centroid.y)
        assert back.symmetric_difference(moved).area < 1e-9 * true_sec.area
    s = C._measure(ROUND)
    assert C._true_section(s, 0.0, 0.0).poly is s.poly                      # no drift: the section itself


# --------------------------------------------------------------------------- #
# the rule, at three presets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("shape", ["plus", "ell"])
def test_a_leaning_plus_or_L_prints_filled_like_the_upright_one(name, shape):
    """A '+' (arms 150 µm, 34 µm thick) or an L (arms 120 µm, 50 µm thick) leaning 75° — and 60° along a diagonal —
    whose drop covers 67 % / 72 % of its true section (ours, under 75 %) is no strut: no column, no STRUT_DROP, a wall
    / fill on every layer, as the same section upright.  (The tilt correction does take it as leaning: un-tilting
    lowers its aspect — before that alone made it a strut.)"""
    p = _prof(name)
    true_sec = PLUS if shape == "plus" else ELL
    cv = _true_cover(true_sec, p)
    assert cv < C.STRUT_DROP_COVER_MIN and C._cover_pct_text(cv) == ("67" if shape == "plus" else "72")
    for lean, along in ((90.0, 0.0), (75.0, 0.0), (60.0, 45.0)):
        layers = _stack(true_sec, lean, p, along)
        if lean < 90.0:
            s = C._measure(layers[N // 2].polygons[0])
            cot = 1.0 / math.tan(math.radians(lean))
            _, a_u, _ = C._untilt(s, cot * math.cos(math.radians(along)), cot * math.sin(math.radians(along)))
            assert a_u < s.aspect                                           # taken as leaning
        res = C.classify(layers, p)
        assert res.columns == [], (shape, lean, along)
        assert not [f for f in res.flags if f.code == C.STRUT_DROP_CODE]
        assert res.counts["strut_low_cover"] == N, (shape, lean, along, res.counts)
        assert sorted({f.k for f in res.paths}) == list(range(N)), (shape, lean, along)


@pytest.mark.parametrize("name", PRESETS)
def test_a_leaning_round_strut_stays_a_strut_and_warns_only_where_its_lean_stretches_it(name):
    """A round Ø 90 µm strut: its true section is a circle its drop covers in full, so it is a strut at any lean.  At
    45° its drop covers sin 45° = 71 % of the sliced section — the STRUT_DROP WARN on every layer; at 75° 97 %: none.
    (Whether 45° prints at all is the ANGLE rule's: under 300-LFP's 55° and 300-NMC's 69.1° it FAILs — test_v11_s2.)"""
    p = _prof(name)
    assert _true_cover(ROUND, p) > 0.999                    # (a 128-gon: its vertices just past the disc)
    for lean, along in ((45.0, 0.0), (45.0, 120.0), (75.0, 0.0), (75.0, 250.0)):
        res = C.classify(_stack(ROUND, lean, p, along), p)
        assert len(res.columns) == 1 and [k for k, _, _ in res.columns[0].centers] == list(range(N)), (lean, along)
        assert res.counts["strut_low_cover"] == 0
        assert 2000 * printed_arc_radius_for(p, res.columns[0].radius_mm) == pytest.approx(90.0, abs=0.5)
        sd = [f for f in res.flags if f.code == C.STRUT_DROP_CODE]
        if lean == 45.0:
            assert sorted(f.k for f in sd) == list(range(N)), (lean, along)
            assert all("covers only 71 % of its" in f.message for f in sd), sd[0].message
        else:
            assert sd == [], (lean, along)
    # the boundary (ours): sin(lean) = 75 % at 48.6°; only preset 300's critical angle is below it
    assert math.degrees(math.asin(C.STRUT_DROP_COVER_MIN)) == pytest.approx(48.59, abs=0.01)
    assert (p.critical_angle_deg < 48.59) == (name == "300")


# --------------------------------------------------------------------------- #
# the committed fixtures, sliced
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", PRESETS)
def test_the_leaning_cross_fixture_prints_filled(synth, name):
    """`SYNTH_strut_cross_lean75_h100` (the strut, a '+' leaning 75°): no column and no STRUT_DROP; each layer one
    wall / fill whose deposit covers its section and stays within half a bead of it (its 34 µm arms are under one line:
    one bead wide, centred — the rules card's exception to D2; the bead widens with the layers stacked at 300-LFP /
    300-NMC, `preview.coverage.bead_width_mm`); no FAIL and nothing off the material."""
    p = _prof(name)
    res = slice_stl(synth("SYNTH_strut_cross_lean75_h100"), p, scale=1.0, workers=1)
    plan = res.plan
    assert plan.columns == [] and not [f for f in plan.flags if f.code == C.STRUT_DROP_CODE]
    assert res.classify_counts["strut_low_cover"] == plan.n_layers == (27 if name == "300-NMC" else 50)   # (the top part-layer at NMC)
    for L in plan.layers:
        sec = L.polygons[0]
        assert len(L.polygons) == 1 and [f for f in plan.paths if f.k == L.k], L.k
        dep = deposited_geometry(plan, L.k)
        assert dep.intersection(sec).area / sec.area > 0.99, L.k
        out = dep.difference(sec)
        far = 0.0 if out.is_empty else max(sec.distance(Point(xy)) for xy in shapely.get_coordinates(out))
        assert far <= (bead_width_mm(p, L.k + 1) - 0.034) / 2 + 1e-3, (L.k, far)
    rv = review(res)
    assert rv["fail"] == 0 and rv["drops"] == 0 and rv["drops_off"] == 0


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("stl", ["SYNTH_cyl_tilt30_d60_h400", "SYNTH_cyl_tilt60_d60_h400",
                                 "SYNTH_cyl_oblique30_d60_h400", "SYNTH_strut_tilt20_d40_h200"])
def test_round_leaning_struts_stay_one_column(synth, name, stl):
    """The committed round leaning struts are still one drop column on every layer (their true sections are circles
    their drops cover): the rule changes only leaning sections that are not round."""
    res = slice_stl(synth(stl), _prof(name), scale=1.0, workers=1)
    plan = res.plan
    assert len(plan.columns) == 1 and len(plan.columns[0].centers) == plan.n_layers, [
        (c.id, c.k_start, c.k_end) for c in plan.columns]
    assert res.classify_counts["strut_low_cover"] == 0
