"""v1.5 (2026-11-09): closer to the body — posts keep one radius, a bored column keeps close to the model's
size, touching-by-design CLEARANCE is information, a widened bore's GAP folds into its line; the 3D view's Z line at the
corner nearest the camera, no "% below the critical angle" for a design built from layers, `widen_below` inside the
part's footprint.  Synthetic inputs only."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest

pytest.importorskip("shapely")

import shapely  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from ajslice.model import BuildPlan, Column, Flag, PathFeature, ProcessProfile, Severity, SliceLayer  # noqa: E402
from ajslice.optimize import elements as EL  # noqa: E402
from ajslice.optimize.contracts import SectionStack  # noqa: E402
from ajslice.rules import constraints as C  # noqa: E402


def app_profile() -> ProcessProfile:
    """Preset 300: droplet 30 µm, layer 2 µm, critical 40°."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _stack(secs, name="t") -> SectionStack:
    h = app_profile().layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * h for k in range(len(secs))], layer_height_mm=h,
                        name=name)


class _NoKeep:
    def at(self, k, b):
        return None

    def body_at(self, k, p):
        return None


# --------------------------------------------------------------------------- B1 posts
def _stepped_post():
    """A plate, then a post leaning 1 µm per layer whose section steps 16 → 20 → 24 µm in radius (each step past the
    slicer's step limit, so it starts a new column).

    v1.6 D1 (2026-11-10; for the one-Arc limit): a drop's Arc radius is d/2 + (W − line)/2, at
    least d/2 — the 16 / 20 / 24 µm sections (Ø 32–48 µm) are all under one line and would be one column of ArcR 15 µm.
    The post's section now steps 27.6 → 30.6 µm in radius (Ø 55.2 → 61.2 µm, ArcR 15.1 → 18.1 µm, one step past the
    2.38 µm limit)."""
    secs = []
    for k in range(30):
        if k < 3:
            secs.append(box(-0.15, -0.15, 0.15, 0.15))
        else:
            r = 0.0276 if k < 12 else 0.0306
            secs.append(Point(0.001 * (k - 3), 0.0).buffer(r, quad_segs=32))
    return _stack(secs, "post")


def test_post_chains_join_the_columns_of_one_post():
    from ajslice.optimize.posts import post_chains
    cs = [Column(id="P000", centers=[(k, 0.001 * k, 0.0) for k in range(3, 12)], radius_mm=0.016),
          Column(id="P001", centers=[(k, 0.001 * k, 0.0) for k in range(12, 20)], radius_mm=0.020),
          Column(id="P002", centers=[(k, 0.5, 0.0) for k in range(12, 20)], radius_mm=0.020)]      # another post
    ch = post_chains(cs, 0.030)
    assert [[c.id for c in c_] for c_ in ch] == [["P000", "P001"], ["P002"]]


def test_a_leaning_post_keeps_one_radius():
    from ajslice.optimize.posts import steady_posts
    from ajslice.optimize.repair import fail_layers
    from ajslice.pipeline import slice_sections
    prof = app_profile()
    st = _stepped_post()
    res = slice_sections(st, prof, name="post")
    radii = sorted({round(c.radius_mm * 1000, 1) for c in res.plan.columns})
    assert len(res.plan.columns) == 2 and radii == [15.1, 18.1]                # before: two radii, one step (D1)
    new, rep, left = steady_posts(st, prof, res, keep=_NoKeep())
    assert rep is not None and not left and rep.op == "repair"
    # (v1.6 D1: `posts` names the post's section radius, 30.6 µm, its "drop radius"; the Arc is 18.1 µm — reported)
    assert "15.1 → 18.1 µm" in rep.details[0] and "one drop radius 30.6 µm" in rep.details[0]
    res2 = slice_sections(new, prof, name="post")
    assert not fail_layers(res2)
    assert [(round(c.radius_mm * 1000, 1), c.centers[0][0], c.centers[-1][0]) for c in res2.plan.columns] == \
        [(18.1, 3, 29)]                                                          # after: one column, the widest
    for k in range(3, 30):                                                      # the centres (the lean) are kept
        assert new.sections[k].centroid.distance(st.sections[k].centroid) < 1e-6
        assert new.sections[k].contains(st.sections[k].buffer(-1e-7))         # only material added


def test_the_optimizer_keeps_a_steady_post_only_when_its_slice_confirms_it(monkeypatch):
    from ajslice.optimize import candidates as CA
    from ajslice.optimize import posts as PO
    from ajslice.pipeline import slice_sections
    prof = app_profile()
    st = _stepped_post()
    res = slice_sections(st, prof, name="post")
    real = PO.steady_posts
    monkeypatch.setattr(PO, "steady_posts", lambda s_, p_, r_: real(s_, p_, r_, keep=_NoKeep()))
    st2, reps, res2 = CA.steadied(st, [], res, prof, None, "post")
    assert st2 is not st and [r.op for r in reps] == ["repair"] and len(res2.plan.columns) == 1
    assert st2.meta["posts_left"] == []


def test_a_post_that_would_reach_into_an_opening_is_left_and_said():
    from ajslice.optimize.posts import steady_posts
    from ajslice.pipeline import slice_sections
    prof = app_profile()
    st = _stepped_post()
    res = slice_sections(st, prof, name="post")

    class Window:                                       # an opening right beside the post's foot
        def at(self, k, b):
            return box(0.018, -0.05, 0.08, 0.05) if 3 <= k < 12 else None

        def body_at(self, k, p):
            return None
    new, rep, left = steady_posts(st, prof, res, keep=Window())
    assert rep is None and new is st
    assert len(left) == 1 and "1 post keeps its stepped drop radii (layers 3–29: 15.1 → 18.1 µm)" in left[0]   # D1
    assert "opening" in left[0]


# --------------------------------------------------------------------------- B1 bored column
def _bored(outer_r: float, cap_r: float = 0.0, n: int = 12):
    c = (0.0, 0.0)
    hole = Point(*c).buffer(0.0125, quad_segs=32)                      # a 25 µm bore: narrower than 1.15 × 30 µm
    secs = []
    for k in range(n):
        r = cap_r if (cap_r and k >= n - 3) else outer_r
        secs.append(Point(*c).buffer(r, quad_segs=32).difference(hole))
    e = EL.Element(kind="bore", k0=0, k1=n - 1, regions={k: hole for k in range(n)}, width_mm=0.025, where_mm=c,
                   host_d_mm=2 * max(outer_r, cap_r))
    return _stack(secs, "bore"), e


def test_a_bored_column_keeps_its_outer_size_when_it_is_wide_enough():
    prof = app_profile()
    st, e = _bored(0.080)                    # 160 µm across: wider than the pillar size, a wall of one line fits
    new, rep = EL.widen_bores(st, prof, [e])
    assert "no column within" not in rep.details[0]
    for k in range(st.n_layers):                                       # the bore opened, nothing grown outside
        assert new.sections[k].convex_hull.area == pytest.approx(st.sections[k].convex_hull.area, rel=1e-6)


def test_a_narrow_bored_column_says_its_size_against_the_model_and_why():
    prof = app_profile()
    st, e = _bored(0.030, cap_r=0.040)                                 # a 60 µm shaft under an 80 µm cap
    roof = box(0.035, -0.1, 0.3, 0.1)                                  # a roof beside the shaft's foot: not the column
    st.sections[0] = shapely.union(st.sections[0], roof).difference(Point(0, 0).buffer(0.0125, quad_segs=32))
    new, rep = EL.widen_bores(st, prof, [e])
    shaft = [EL._across(new.sections[k]) * 1000 for k in range(1, 9)]
    cap = [EL._across(new.sections[k]) * 1000 for k in (9, 10, 11)]
    assert min(shaft) >= 149.0                                         # the wall disc a bore needs to print open
    assert min(cap) > max(shaft)                                       # the cap keeps its jut over the tube
    m_um, d_um = rep.params["outer_um"][0]
    assert m_um == pytest.approx(80.0, abs=0.5) and d_um == pytest.approx(max(cap), abs=0.5)
    line = rep.details[0]
    assert f"×{d_um / m_um:.1f} the model's 80 µm column" in line and "no column within ×1.2 keeps the bore open" in line
    assert "120 µm it prints as one drop per layer" in line


def test_the_widened_bore_sentence_names_its_column():
    prof = app_profile()
    e = EL.Element(kind="bore", k0=181, k1=234, regions={}, width_mm=0.029, where_mm=(-0.047, 0.0))
    e.info = {"after_um": 34.5, "has_um": 29.0, "wall_um": 57.8, "outer_um": 150.0, "model_outer_um": 68.5}
    t = EL._sentence(e, "widened", 0.57, 0.0, prof, 470.0)
    assert t.startswith("keeps the bore near (-47, 0) µm at layers 181–234 (29 µm across): widened to 34 µm")
    assert "its column 150 µm, ×2.2 the model's 68 µm column — no column within ×1.2" in t


# --------------------------------------------------------------------------- B1 GAP folds into the bore's line
def test_a_widened_bores_gap_flags_fold_into_its_line():
    prof = app_profile()
    plan = BuildPlan(name="T", profile=prof, cal_box_mm=None)
    plan.flags = [Flag(Severity.WARN, "GAP", f"k={k}: of the 1 gap(s) of the pattern here, one-trace strokes (55 µm) "
                       "close 1 more — the pattern is not kept", k=k, xy_mm=(-0.047, 0.001)) for k in range(181, 190)]
    plan.flags += [Flag(Severity.WARN, "GAP", "k=42: a real gap elsewhere", k=42, xy_mm=(-0.263, 0.0)),
                   Flag(Severity.WARN, "GAP", "k=185: a real gap on another part", k=185, xy_mm=(0.2, 0.0))]
    judged = [{"kind": "bore", "k0": 181, "k1": 234, "status": "widened", "where_um": [-47.0, 0.0],
               "width_um": 29.0, "after_um": 34.5, "wall_um": 57.8, "outer_um": 150.0, "text": "keeps the bore"}]
    before = id(plan.flags)
    n = EL.fold_gaps(judged, plan, prof)
    assert n == 9 and id(plan.flags) != before                         # a new list: statuses are counted again
    warn = [f for f in plan.flags if f.severity == Severity.WARN]
    assert sorted(f.k for f in warn) == [42, 185]                      # the real gaps stay
    assert judged[0]["text"] == ("keeps the bore; on layers 181–189 its wall is thinner than one printed line, and "
                                 "the one-line trace there closes it")
    assert judged[0]["gap_layers"] == list(range(181, 190))
    assert all("said in the bore's own line" in f.message for f in plan.flags if f.severity == Severity.INFO)


# --------------------------------------------------------------------------- B1 CLEARANCE touching by design
def _wall(k: int, i: int, y: float, x0: float = -0.1, x1: float = 0.1) -> PathFeature:
    return PathFeature(k=k, kind="wall", vertices=[(x0, y), (x1, y)], bulges=[0.0, 0.0], closed=False,
                       layer_name="PATH", id=f"W{k}_{i}_0")


def _plan(paths, design, n):
    plan = BuildPlan(name="T", profile=app_profile(), paths=list(paths), cal_box_mm=None)
    plan.layers = [SliceLayer(k=k, z_mm=(k + 0.5) * 0.002) for k in range(n)]
    plan.design = dict(design)
    return plan


def test_touching_by_design_clearance_is_information():
    # two walls 70 µm apart (beads 15 µm apart, under the 60 µm clearance) on layers 0–4; on layer 5 the design joins
    # them into one shape (a roof): the space between them is material within 5 layers → INFO "touching by design"
    a, b = box(-0.1, -0.045, 0.1, -0.025), box(-0.1, 0.025, 0.1, 0.045)
    design = {k: shapely.union_all([a, b]) for k in range(5)}
    design[5] = box(-0.1, -0.045, 0.1, 0.045)
    paths = [w for k in range(5) for w in (_wall(k, 0, -0.035), _wall(k, 1, 0.035))]
    fl = [f for f in C.check_clearance(_plan(paths, design, 6)) if f.code == "CLEARANCE"]
    assert len(fl) == 1 and fl[0].severity == Severity.INFO and C.BY_DESIGN_TEXT in fl[0].message
    assert "join into one shape at layer 5" in fl[0].message and fl[0].feature_ids == ("W0_0_0", "W0_1_0")
    # the same walls on 12 layers: layers 0–6 are more than 5 layers from the roof — a real near miss, WARN
    design12 = {k: shapely.union_all([a, b]) for k in range(12)}
    design12[12] = box(-0.1, -0.045, 0.1, 0.045)
    paths12 = [w for k in range(12) for w in (_wall(k, 0, -0.035), _wall(k, 1, 0.035))]
    fl = [f for f in C.check_clearance(_plan(paths12, design12, 13)) if f.code == "CLEARANCE"]
    assert len(fl) == 1 and fl[0].severity == Severity.WARN and "on 12 layer(s) k=0–11" in fl[0].message
    # never joined: WARN as before
    fl = [f for f in C.check_clearance(_plan(paths, {k: shapely.union_all([a, b]) for k in range(6)}, 6))
          if f.code == "CLEARANCE"]
    assert len(fl) == 1 and fl[0].severity == Severity.WARN


def test_pillars_that_join_by_design_are_information():
    a = Column(id="P000", centers=[(k, 0.0, 0.0) for k in range(4)], radius_mm=0.02)
    b = Column(id="P001", centers=[(k, 0.07, 0.0) for k in range(4)], radius_mm=0.02)     # edge gap 30 µm
    design = {k: shapely.union_all([Point(0, 0).buffer(0.02), Point(0.07, 0).buffer(0.02)]) for k in range(4)}
    design[4] = box(-0.02, -0.02, 0.09, 0.02)                                              # a lintel joins them
    plan = BuildPlan(name="T", profile=app_profile(), columns=[a, b], cal_box_mm=None)
    plan.layers = [SliceLayer(k=k, z_mm=(k + 0.5) * 0.002) for k in range(5)]
    plan.design = design
    fl = C.check_column_clearance(plan)
    assert len(fl) == 1 and fl[0].severity == Severity.INFO and C.BY_DESIGN_TEXT in fl[0].message
    plan.design = {k: design[k] for k in range(4)}                                         # no lintel
    fl = C.check_column_clearance(plan)
    # v1.6: edge to edge of what PRINTS — each ArcR 20 µm drop prints r 32.5 µm (M1), so the 30 µm
    # design gap prints 70 − 65 = 5 µm
    assert len(fl) == 1 and fl[0].severity == Severity.WARN and fl[0].message.startswith("P000–P001: edge gap 5 µm")


def test_a_thin_wall_trace_flag_that_touches_is_settled_and_others_are_not():
    # 2026-11-09: the overlap counts as by design only where the layer's design holds the midpoint (the model joins
    # the two there); the same flag across a gap the model keeps stays a WARN (blind test_b06: two walls 6 µm apart)
    t0 = Flag(Severity.WARN, "CLEARANCE", "N1_2_0–O1_2: path–path edge gap -12 µm < 60 µm at k=1 (overspray fuse "
              "risk); closest -12 µm at k=1, on this layer only (edge gap (ours))", k=1, xy_mm=(0.0, 0.0),
              feature_id="N1_2_0", feature_ids=("N1_2_0", "O1_2"))
    apart = _plan([], {1: shapely.union_all([box(-0.1, -0.05, 0.1, -0.003), box(-0.1, 0.003, 0.1, 0.05)])}, 3)
    apart.flags = [t0]
    assert C.settle_clearance(apart) == 0 and apart.flags[0] is t0
    plan = _plan([], {1: box(-0.1, -0.05, 0.1, 0.05)}, 3)
    t = Flag(Severity.WARN, "CLEARANCE", "N1_2_0–O1_2: path–path edge gap -12 µm < 60 µm at k=1 (overspray fuse risk); "
             "closest -12 µm at k=1, on this layer only (edge gap (ours))", k=1, xy_mm=(0.0, 0.0),
             feature_id="N1_2_0", feature_ids=("N1_2_0", "O1_2"))
    own = Flag(Severity.WARN, "CLEARANCE", "O1_0–W1_1_0: path–path edge gap -5 µm < 60 µm at k=1 (overspray fuse "
               "risk); closest -5 µm at k=1, on this layer only", k=1, xy_mm=(0.0, 0.0), feature_id="O1_0",
               feature_ids=("O1_0", "W1_1_0"))
    plan.flags = [t, own]
    assert C.settle_clearance(plan) == 1
    assert plan.flags[0].severity == Severity.INFO and "beads already overlap at k=1" in plan.flags[0].message
    assert plan.flags[1] is own                         # check_clearance's own lines are judged where it makes them


# --------------------------------------------------------------------------- B2 widen_below
def test_widen_below_stays_inside_the_footprint_and_says_its_own_reach():
    from ajslice.optimize.envelope import footprint_of, reach_mm, widen_below
    prof = app_profile()
    plate = box(-1.0, -1.0, 1.0, 1.0)                                  # a 2 mm plate …
    ledge = box(0.95, -0.05, 1.012, 0.05)                              # … whose top layers jut 12 µm past its edge
    secs = [plate] * 8 + [shapely.union(plate, ledge)] * 3
    st = _stack(secs, "plate")
    new, rep = widen_below(st, prof, intent="preserve", mode="solid")
    foot = footprint_of(st)
    for k in range(st.n_layers):
        extra = new.sections[k].difference(foot)
        assert all(p.buffer(-1e-5).is_empty for p in shapely.get_parts(extra)), k   # nothing real past it
    line = next(d for d in rep.details if d.startswith("Layers "))
    reach = float(line.rsplit("reaching up to ", 1)[1].split(" µm")[0])
    assert 0 < reach < 20, line                                        # its own reach, not the plate's 2 mm
    assert reach_mm(box(0, 0, 0.01, 0.01), box(-1, -1, 0, 1)) == pytest.approx(0.01)        # directed: 10 µm


# --------------------------------------------------------------------------- B2 the 3D view and the header
def test_the_z_line_stands_at_the_corner_nearest_the_camera():
    pytest.importorskip("PySide6")
    from ajslice.gui.view3d import CAMERA_PRESETS, _Plate
    assert _Plate.nearest_corner(CAMERA_PRESETS["iso"][1]) == (1, -1)       # iso looks from +x −y
    assert _Plate.nearest_corner(0.0) == (1, 1)
    assert _Plate.nearest_corner(135.0) == (-1, 1)
    assert _Plate.nearest_corner(-135.0) == (-1, -1)


def test_no_below_critical_share_for_a_design_built_from_layers():
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from ajslice.gui.stl_panel import layer_built
    assert layer_built(SimpleNamespace(candidate=object(), design=None))
    assert layer_built(SimpleNamespace(candidate=None, design={"version": "1.4.0"}))
    assert not layer_built(SimpleNamespace(candidate=None, design=None))
