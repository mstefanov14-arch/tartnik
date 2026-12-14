"""
v1.6 WP-B (2026-11-10): the classifier — what is a strut, how wide a pillar prints, where the bead runs.

* review F2 / T08: a section is a strut only when its one drop lands on it (the centroid is material) and covers at
  least STRUT_DROP_COVER_MIN of it (a leaning strut the tilt correction accepts keeps its STRUT_DROP WARN instead);
  a thin tube prints as one closed wall path, not as one drop in its hole.
* D1 (Mike 2026-11-10): a strut of designed width W takes ArcR = d/2 + (W − line)/2 (it prints W by the drop model,
  M1); W at or under one line keeps ArcR = d/2 (one line wide, and says so); one Arc up to the widest width it prints
  to size, stroke + 2 droplets at ArcR 3d/2 (v1.6 D1, Mike 2026-11-10 11:49: "if the solid post was solid in the
  original stl then it should remain a solid filled pillar") — a wider compact post up to the pillar limit prints
  traced, outline + fill with the bead inside.
* D2: in ``edge="auto"`` every body's outline bead runs inside the outline (no flat-pad exception); *Full coverage*
  (``edge="contour"``) stays the user's choice and prints one line wider.
* D3: thick-wall rings start half the line width inside the contour; a feature under one line prints one line wide.
* ``stack.meta["no_strut"]`` (WP-E's hook): a section whose centroid lies in one of its layer's polygons is never a
  strut.

Every rule at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3), on SYNTHETIC shapes only.
Widths are measured on layer 0, where the preview's bead is one line wide at every preset (300-LFP / 300-NMC widen it
with the stack's height, `line_width_by_layers`). Numbers are ours.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest
import shapely
import trimesh
from shapely.geometry import LineString, Point, box

from ajslice.model import ProcessProfile, SliceLayer, printed_arc_radius_for
from ajslice.optimize.contracts import SectionStack
from ajslice.pipeline import slice_mesh_obj, slice_sections, slice_stl
from ajslice.preview.coverage import deposited_geometry
from ajslice.review import review
from ajslice.tests._extrude import extrude

C = importlib.import_module("ajslice.slicer.classify")       # (the package re-exports the function under that name)
SYNTH = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v160"
PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40)
    return ProcessProfile.from_nozzle(name)


@pytest.fixture(scope="module", params=PRESETS)
def prof(request):
    return _prof(request.param)


def _slice(mesh, p, **kw):
    return slice_mesh_obj(mesh, p, scale=1.0, center_xy=False, cal_box_mm=None, workers=1, **kw)


def _stack(secs, p, meta=None):
    h = p.layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * h for k in range(len(secs))], layer_height_mm=h,
                        name="synthetic", meta=dict(meta or {}))


# --------------------------------------------------------------------------- #
# the limits (D1)
# --------------------------------------------------------------------------- #
def test_one_arc_prints_to_size_up_to_one_line_and_two_droplets():
    """The widest strut one Arc prints to size inside the clamp [d/2, 3d/2]: the stroke (one line) + 2 droplets — 115 µm
    at preset 300, 116.3 µm at 300-LFP / 300-NMC (56.3 µm line) — under the 120 µm pillar limit, so that is the strut
    limit; a lower pillar limit wins (v1.6 D1, Mike 2026-11-10 11:49; was one line + 0.25 droplet, 62.5 / 63.8 µm, by
    the pins' open-core rule, which no longer applies to struts)."""
    from dataclasses import replace
    for name, want in (("300", 115.0), ("300-LFP", 116.3), ("300-NMC", 116.3)):
        p = _prof(name)
        assert 1000 * C.one_arc_max_width_mm(p) == pytest.approx(want, abs=1e-6)
        assert 1000 * C.strut_max_width_mm(p) == pytest.approx(want, abs=1e-6)
        assert 1000 * C.strut_max_width_mm(replace(p, pillar_max_diam_um=50.0)) == pytest.approx(50.0)
        d, L = p.droplet_mm, p.arc_stroke_mm
        # D1: ArcR = d/2 + (W − line)/2 prints W; W ≤ one line keeps d/2
        for w_um in (57.0, 60.0, 77.0, 100.0, want):
            r = C.strut_arc_radius_mm(p, w_um / 1000)
            assert r == pytest.approx(d / 2 + (w_um / 1000 - L) / 2)
            assert 2000 * printed_arc_radius_for(p, r) == pytest.approx(w_um)
        for w_um in (20.0, 30.0, 45.0, 1000 * L):
            assert C.strut_arc_radius_mm(p, w_um / 1000) == pytest.approx(d / 2)
        assert C.strut_arc_radius_mm(p, 1.0) == pytest.approx(C.ARC_R_CAP_DROPLETS * d)   # today's clamp
        assert C.strut_arc_radius_mm(p, (want + 1.0) / 1000) == pytest.approx(C.ARC_R_CAP_DROPLETS * d)


# --------------------------------------------------------------------------- #
# review T08 / F2: a thin tube is a wall, not a drop in its hole
# --------------------------------------------------------------------------- #
TUBES = ((200, 4), (200, 10), (200, 20), (200, 29), (200, 31), (200, 40), (400, 4), (400, 10), (1000, 4), (1000, 10))


@pytest.mark.parametrize("name", PRESETS)
def test_t08_ten_tubes_print_as_one_closed_wall_path(name):
    """`docs/qa/repro/t08_thin_ring.py` as a test: every tube is one closed wall path per layer whose deposit covers
    100 % of the wall — no drop at the tube's centre (1.5.0: four of ten were one drop covering 0 %)."""
    p = _prof(name)
    for D, t in TUBES:
        ring = Point(0, 0).buffer(D / 2000, 64).difference(Point(0, 0).buffer(D / 2000 - t / 1000, 64))
        r = _slice(extrude(ring, 0.012), p)
        assert r.plan.columns == [], (D, t)
        for L in r.plan.layers:
            paths = [pf for pf in r.plan.paths if pf.k == L.k]          # (300-NMC repeats a wall to match its growth)
            assert len({tuple(pf.vertices) for pf in paths}) == 1, (D, t, L.k)
            assert all(pf.kind == "wall" and pf.closed for pf in paths), (D, t, L.k)
            dep = deposited_geometry(r.plan, L.k)
            assert dep.intersection(ring).area / ring.area > 0.999, (D, t, L.k)
        assert not [f for f in r.plan.flags if f.code == C.STRUT_DROP_CODE]


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("stl", ["SYNTH_v160_tube200_10.stl", "SYNTH_v160_tube400_4.stl"])
def test_the_review_counts_no_drop_off_the_material_on_the_thin_tubes(name, stl):
    """`ajslice review` on the v1.6 thin-tube fixtures (1.5.0 / WP-0: 20 of 20 drops off the material, deposit ÷ design
    161–172 %): no drop, nothing off the material, no WARN."""
    res = slice_stl(str(SYNTH / stl), _prof(name), scale=1.0, cal_box_mm=None, workers=1)
    rv = review(res)
    assert rv["drops"] == 0 and rv["drops_off"] == 0 and rv["warn"] == 0 and rv["fail"] == 0


def test_a_section_whose_drop_covers_too_little_is_not_a_strut():
    """A T-shaped section (an 80 × 15 µm bar on a 15 × 60 µm stem; Ø 51.7 µm by its area, centroid on the stem): its one
    drop (a 55 µm disc) covers 56 % of it (ours) — under STRUT_DROP_COVER_MIN, so it prints as a wall, not a strut.
    The same section as a round disc of that area stays a strut."""
    p = _prof("300")
    tee = box(-0.040, 0.060, 0.040, 0.075).union(box(-0.0075, 0.0, 0.0075, 0.060))
    s = C._measure(tee)
    assert shapely.intersects_xy(tee, s.cx, s.cy)
    cover = C.strut_drop_cover(tee, s.cx, s.cy, C.strut_arc_radius_mm(p, s.d_true), p.droplet_mm, p.arc_stroke_mm)
    assert cover < C.STRUT_DROP_COVER_MIN
    res = C.classify([SliceLayer(k=0, z_mm=0.001, polygons=[tee])], p)
    assert res.columns == [] and res.counts["strut_low_cover"] == 1 and res.paths
    disc = Point(0, 0).buffer(math.sqrt(tee.area / math.pi), quad_segs=32)
    res2 = C.classify([SliceLayer(k=0, z_mm=0.001, polygons=[disc])], p)
    assert len(res2.columns) == 1 and res2.counts["strut_low_cover"] == 0


# --------------------------------------------------------------------------- #
# review T05 / F5, D1–D3: what prints is the model's width
# --------------------------------------------------------------------------- #
WALLS = (30, 40, 55, 60, 70, 82, 90, 100, 110, 130, 150, 165, 180, 220, 300)
POSTS = (30, 45, 55, 60, 77, 90, 100, 110, 120, 125, 140, 180)


def _outside_um(dep, design) -> float:
    """How far the deposit reaches outside the design (µm, 0 inside)."""
    out = dep.difference(design)
    if out.is_empty or out.area < 1e-12:
        return 0.0
    return 1000.0 * max(design.distance(Point(xy)) for xy in shapely.get_coordinates(out))


def test_t05_walls_print_at_their_designed_width(prof):
    """`docs/qa/repro/t05_wall_width.py` as a test (walls): 55–300 µm walls print within 5 µm of the design and inside
    it (1.5.0 / WP-0: +25 µm for 70–110, +55 µm for 130–300); narrower walls print one line wide, centred, and the slice
    says so (an INFO naming them)."""
    L = prof.line_width_um
    for t in WALLS:
        g = box(-t / 2000, -0.3, t / 2000, 0.3)
        r = _slice(extrude(g, 0.008), prof)
        dep = deposited_geometry(r.plan, 0)
        cut = dep.intersection(LineString([(-1, 0), (1, 0)]))
        span = (cut.bounds[2] - cut.bounds[0]) * 1000
        said = [f for f in r.plan.flags if f.code == C.NARROW_CODE]
        if t >= 55:
            assert abs(span - t) <= 5.0 + 1e-6, (t, span)
            if t >= L:
                assert _outside_um(dep, g) < 1.0, t
        else:
            assert span == pytest.approx(L, abs=0.5), (t, span)           # one line wide, centred
        if t < L / C.STRUT_WIDER_TOL:                                      # narrower than one line: it says so
            assert said and f"{L:g} µm" in said[0].message, t
        else:
            assert not said, t
        assert cut.length * 1000 == pytest.approx(span, abs=0.5)          # no gap across the wall


def test_t05_posts_print_at_their_designed_width(prof):
    """T05 (posts): 55–180 µm posts print within 5 µm of the design (1.5.0 / WP-0: +25 µm for 30–90 µm columns,
    +55 µm for 125–180 µm fills); a post up to one line + 2 droplets wide (115 / 116.3 µm) is one drop column with the
    D1 radius (v1.6 D1, Mike 2026-11-10 11:49), a wider one prints traced or as a fill (outline + fill, inside its
    outline, solid); a post narrower than one line prints one line wide and its STRUT_WIDTH INFO says so."""
    L, d = prof.line_width_um, prof.droplet_um
    for D in POSTS:
        g = Point(0, 0).buffer(D / 2000, quad_segs=24)
        r = _slice(trimesh.creation.cylinder(radius=D / 2000, height=0.008, sections=96).apply_translation(
            [0, 0, 0.004]), prof)
        dep = deposited_geometry(r.plan, 0)
        b = dep.bounds
        printed = (b[2] - b[0]) * 1000
        cols = r.plan.columns
        if D <= 1000 * C.one_arc_max_width_mm(prof):
            assert len(cols) == 1 and not [pf for pf in r.plan.paths if pf.k == 0], D
            want_r = max(d / 2, d / 2 + (D - L) / 2)
            assert 1000 * cols[0].radius_mm == pytest.approx(want_r, abs=0.3), D
        else:
            assert cols == [] and {pf.kind for pf in r.plan.paths if pf.k == 0} <= {"outline", "fill"}, D
            assert _outside_um(dep, g) < 1.0, D
            assert dep.contains(Point(0, 0))                               # solid: no open core
        if D >= 55:
            assert abs(printed - D) <= 5.0, (D, printed)
        else:
            assert printed == pytest.approx(L, abs=0.5), (D, printed)
            w = [f for f in r.plan.flags if f.code == "STRUT_WIDTH"]
            assert w and "narrower than one line" in w[0].message, D


def test_a_4mm_pad_prints_4mm_across_unless_full_coverage(prof):
    """D2: a 4 mm flat pad prints 4 mm across in "auto" (1.5: the flat-pad rule put its bead on the contour — one line
    wider); *Full coverage* (``edge="contour"``) is the user's explicit choice and prints one line wider."""
    L = prof.line_width_um
    pad = Point(0, 0).buffer(2.0, quad_segs=64)
    for edge, want in (("auto", 4000.0), ("contour", 4000.0 + L)):
        r = _slice(extrude(pad, 2 * prof.layer_height_mm), prof, edge=edge)
        b = deposited_geometry(r.plan, 0).bounds
        assert (b[2] - b[0]) * 1000 == pytest.approx(want, abs=2.0), edge
        c = r.classify_counts
        assert (c["edge_inset"] > 0, c["edge_contour"] > 0) == ((True, False) if edge == "auto" else (False, True))


def test_a_thick_wall_ring_starts_half_a_line_in():
    """D3: `fill.concentric_fill` takes the bead width; the first ring is half of it inside the contour."""
    from ajslice.slicer.fill import concentric_fill
    wall = box(0, 0, 0.1, 0.6)
    for bead in (0.055, 0.0563):
        out = concentric_fill(wall, bead, 0.015, 1e-5)
        xs = [x for verts, _ in out for x, _ in verts]
        assert min(xs) == pytest.approx(bead / 2, abs=1e-6) and max(xs) == pytest.approx(0.1 - bead / 2, abs=1e-6)


# --------------------------------------------------------------------------- #
# work-package's hook: stack.meta["no_strut"]
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("form", ["list", "dict", "polygon"])
def test_no_strut_regions_print_as_wall_or_fill(form):
    """A Ø 40 µm post (one drop column without the hook) inside a `meta["no_strut"]` region on layers 2–4 is no strut
    there: those layers print as a wall / fill and the post's other layers stay a column."""
    p = _prof("300")
    n = 7
    post = Point(0.1, 0.0).buffer(0.020, quad_segs=32)
    region = box(0.05, -0.05, 0.15, 0.05)
    far = Point(0.6, 0.0).buffer(0.020, quad_segs=32)                      # another post, never in a region
    if form == "list":
        ns = [[region] if 2 <= k <= 4 else [] for k in range(n)]
    elif form == "dict":
        ns = {k: [region] for k in (2, 3, 4)}
    else:
        ns = {k: region for k in (2, 3, 4)}
    plain = slice_sections(_stack([post.union(far)] * n, p), p, cal_box_mm=None, workers=1).plan
    assert {k for c in plain.columns for (k, x, _) in c.centers if abs(x - 0.1) < 1e-6} == set(range(n))
    res = slice_sections(_stack([post.union(far)] * n, p, meta={"no_strut": ns}), p, cal_box_mm=None, workers=1)
    plan = res.plan
    on = {k for c in plan.columns for (k, x, _) in c.centers if abs(x - 0.1) < 1e-6}
    # 2026-11-11 (work-package fix 1; was `on == {0, 1, 5, 6}`): above the region the post's drop (one line, 55 µm) would stand
    # on layer 4's 40 µm section — SUPPORT (work-package) counts that section, a 7.5 µm flat jut (FAIL at 300, ours) — and the
    # section itself does not jut, so layers 5–6 print traced too; below the region the post stays a column
    assert on == {0, 1}
    assert {k for c in plan.columns for (k, x, _) in c.centers if abs(x - 0.6) < 1e-6} == set(range(n))
    traced = {pf.k for pf in plan.paths if abs(sum(x for x, _ in pf.vertices) / len(pf.vertices) - 0.1) < 0.03}
    assert traced == {2, 3, 4, 5, 6}                                  # (was {2, 3, 4}: the hook's layers, still traced)
    assert res.classify_counts["strut_drop_jut"] == 2 and res.layer_status_counts().get("fail", 0) == 0
    for k in (2, 3, 4):                     # one line wide, centred on the post (not its outline: W + L across)
        dep = deposited_geometry(plan, k).intersection(box(0.0, -0.1, 0.3, 0.1))
        short = min(C.polygon_mrr_dims(dep))
        assert short == pytest.approx(p.line_width_um / 1000, abs=1e-3)
        assert dep.centroid.distance(post.centroid) < 1e-3
    assert res.classify_counts["no_strut"] == 3
