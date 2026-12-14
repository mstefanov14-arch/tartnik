"""1.9: one GAP warning per run of consecutive layers that close the same gaps.

The ring rule of the 1.8 line prints over a gap narrower than one trace on every layer it reaches, and the gap check
warned on each of those layers ("the pattern is not kept").  Now a run of consecutive layers that close the same gaps
and warn of nothing else gets ONE warning, on its first layer, naming the run's layers; each other layer of the run
keeps its own facts as an INFO.  The gaps that count are those that make a layer's warning (closed by the one-trace
strokes, and the printed-over ones when they are at least 5 % of the layer); a layer continues the run when each of
its gaps overlaps one of the layer below's with positive area — a gap that starts closing starts a new warning, one
that ends does not.  A layer that also narrows a gap below the clearance or merges lines warns on its own, as before.  What reads a
layer's gap verdict one layer at a time (the bore / hole fold of the optimizer, the design-loss count of *Find a size*)
reads each layer's own warning, carried as a fact, so its outcome is unchanged.

Geometry: SYNTHETIC plates built in code (holes narrower than the 30 µm min trace, which the slicer prints over), at
preset 300 and 300-LFP."""
from __future__ import annotations

import pytest
import trimesh
from shapely.geometry import Point, box

from ajslice import pipeline
from ajslice.baseline import _profile
from ajslice.model import BuildPlan, Flag, Severity
from ajslice.slicer import widen as W

from ._extrude import extrude

PRESETS = ("300", "300-LFP")
PLATE_MM = 0.2
HOLE_D_MM = 0.02                      # under the 30 µm min trace at both presets: printed over (closed)


def _plate(xs, ys, h_mm: float):
    """A SYNTHETIC 200 × 200 µm plate, `h_mm` tall, with Ø20 µm holes at every (x, y) of xs × ys (mm)."""
    g = box(0.0, 0.0, PLATE_MM, PLATE_MM)
    for x in xs:
        for y in ys:
            g = g.difference(Point(x, y).buffer(HOLE_D_MM / 2.0, 32))
    return extrude(g, h_mm)


def _slice(mesh, preset):
    return pipeline.slice_mesh_obj(mesh, _profile(preset), workers=1)


def _gap(res, sev=None):
    return [f for f in res.plan.flags if f.code == "GAP" and (sev is None or f.severity == sev)]


# --------------------------------------------------------------------------------------------- the flags themselves
def _gl(k, closed=1, narrow=0, merged=0, gaps=(), factor=2.0, share=0.1, strokes=()):
    """A GapLayer: `gaps` printed over (`share` of the layer), `strokes` closed by the one-trace strokes."""
    return W.GapLayer(k, checked=closed + narrow, closed=closed, narrow=narrow, keep_factor=factor,
                      worst_xy=(0.0, 0.0), filled=closed - len(strokes), closed_share=share, merged=merged,
                      filled_gaps=list(gaps), stroke_gaps=list(strokes))


def _found(gls):
    return [(g, Severity.WARN, f"k={g.k}: facts of layer {g.k}") for g in gls]


A = box(0.0, 0.0, 0.01, 0.01)
A2 = box(0.002, 0.002, 0.012, 0.012)          # overlaps A with positive area
TOUCH = box(0.01, 0.0, 0.02, 0.01)            # only touches A
FAR = box(0.1, 0.1, 0.11, 0.11)


@pytest.mark.tier0
def test_a_run_of_the_same_closed_gaps_warns_once_naming_its_layers():
    out = W._gap_flags(_found([_gl(4, gaps=[A]), _gl(5, gaps=[A2], factor=3.0), _gl(6, gaps=[A])]))
    assert [(f.k, f.severity) for f in out] == [(4, Severity.WARN), (5, Severity.INFO), (6, Severity.INFO)]
    head = out[0].message
    assert head.startswith("k=4: facts of layer 4 — the pattern is not kept on layers 4–6 (the same gaps close on "
                           "each, no new one: one warning for the run); ×3 this size keeps them open"), head
    assert out[1].message.startswith("k=5: facts of layer 5 — no new gap closes here (layers 4–6: one warning, on "
                                     "layer 4)")
    for f in out:                                      # the run and each layer's own warning, as facts
        assert f.ajslice_gap_run == (4, 6)
        assert f.ajslice_layer_warning.startswith(f"k={f.k}: facts of layer {f.k} — the pattern is not kept")


@pytest.mark.tier0
def test_what_breaks_a_run():
    # a gap that only touches, a gap elsewhere, a layer missing, a layer that also narrows a gap or merges lines, a new
    # gap beside the old one, a new gap closed by the strokes
    cases = [
        [_gl(1, gaps=[A]), _gl(2, gaps=[TOUCH])],
        [_gl(1, gaps=[A]), _gl(2, gaps=[FAR])],
        [_gl(1, gaps=[A]), _gl(3, gaps=[A])],
        [_gl(1, gaps=[A]), _gl(2, gaps=[A], narrow=1)],
        [_gl(1, gaps=[A]), _gl(2, gaps=[A], merged=2)],
        [_gl(1, gaps=[A]), _gl(2, gaps=[A, FAR], closed=2)],
        [_gl(1, strokes=[A], share=0.0), _gl(2, strokes=[A, FAR], closed=2, share=0.0)],
    ]
    for gls in cases:
        out = W._gap_flags(_found(gls))
        assert all(f.severity == Severity.WARN for f in out), [f.message for f in out]
        assert all(not hasattr(f, "ajslice_gap_run") for f in out)
        assert [f.message for f in out] == [W._layer_text(g, Severity.WARN, f"k={g.k}: facts of layer {g.k}")
                                            for g in gls]


@pytest.mark.tier0
def test_a_gap_that_ends_does_not_break_a_run():
    out = W._gap_flags(_found([_gl(1, gaps=[A, FAR], closed=2), _gl(2, gaps=[A2]), _gl(3, gaps=[A])]))
    assert [(f.k, f.severity) for f in out] == [(1, Severity.WARN), (2, Severity.INFO), (3, Severity.INFO)]
    assert "on layers 1–3" in out[0].message


@pytest.mark.tier0
def test_printed_over_slivers_under_the_share_do_not_break_a_run():
    """The warning is the gap the strokes close (the printed-over slivers are under 5 % of the layer, information):
    slivers that come and go between layers do not start a new warning while the same gap stays closed."""
    sliver1, sliver2 = box(0.05, 0.05, 0.051, 0.051), box(0.07, 0.03, 0.071, 0.031)
    out = W._gap_flags(_found([_gl(1, gaps=[sliver1], strokes=[A], closed=2, share=0.01),
                               _gl(2, gaps=[sliver2], strokes=[A2], closed=2, share=0.01)]))
    assert [(f.k, f.severity) for f in out] == [(1, Severity.WARN), (2, Severity.INFO)]
    # at 5 % or more the printed-over gaps are the warning too: a new one starts a new warning
    out = W._gap_flags(_found([_gl(1, gaps=[sliver1], strokes=[A], closed=2, share=0.06),
                               _gl(2, gaps=[sliver2], strokes=[A2], closed=2, share=0.06)]))
    assert [(f.k, f.severity) for f in out] == [(1, Severity.WARN), (2, Severity.WARN)]


@pytest.mark.tier0
def test_an_info_layer_and_a_narrowed_gap_are_as_before():
    g1, g2 = _gl(1, gaps=[A]), _gl(2, narrow=1, closed=0)
    out = W._gap_flags([(g1, Severity.INFO, "k=1: f1"), (g2, Severity.WARN, "k=2: f2"),
                        (_gl(3, narrow=1, closed=0), Severity.WARN, "k=3: f3")])
    assert [(f.k, f.severity, f.message) for f in out] == [
        (1, Severity.INFO, "k=1: f1; ×2 this size keeps them open (est., ours)"),
        (2, Severity.WARN, "k=2: f2 — the pattern is not kept; ×2 this size keeps them open (est., ours)"),
        (3, Severity.WARN, "k=3: f3 — the pattern is not kept; ×2 this size keeps them open (est., ours)")]


# --------------------------------------------------------------------------------------------- a sliced plate
@pytest.mark.parametrize("preset", PRESETS)
def test_a_plate_whose_holes_are_printed_over_warns_once(preset):
    """Ten layers of the same nine Ø20 µm holes (7 % of the plate: a GAP warning on each layer before): one warning on
    the first layer, naming layers 0–9, and nine INFO lines; one warning layer instead of ten; no FAIL changes."""
    xs = (0.05, 0.1, 0.15)
    res = _slice(_plate(xs, xs, 0.02), preset)
    n = len(res.plan.layers)
    assert n == 10
    warn, info = _gap(res, Severity.WARN), _gap(res, Severity.INFO)
    assert [f.k for f in warn] == [0] and sorted(f.k for f in info) == list(range(1, n))
    assert f"the pattern is not kept on layers 0–{n - 1}" in warn[0].message
    assert "9 gap(s) narrower than the 30 µm min trace are printed over" in warn[0].message
    for f in info:
        assert f"no new gap closes here (layers 0–{n - 1}: one warning, on layer 0)" in f.message
        assert "9 gap(s) narrower than the 30 µm min trace are printed over" in f.message
        assert f.ajslice_layer_warning == f.message.split(" — no new gap")[0] + " — the pattern is not kept" \
            + f.message.split("one warning, on layer 0)")[1]
    st = {s.k: s for s in res.layer_status()}
    assert st[0].severity == "warn" and "GAP" in st[0].codes
    assert all(st[k].severity in ("ok", "info") for k in range(1, n))


@pytest.mark.parametrize("preset", PRESETS)
def test_two_stacked_plates_with_holes_elsewhere_warn_once_each(preset):
    """Holes at the left (layers 0–4), then at the right (5–9): two runs, two warnings."""
    lo = _plate((0.03, 0.06, 0.09), (0.05, 0.1, 0.15), 0.01)
    hi = _plate((0.12, 0.15, 0.18), (0.05, 0.1, 0.15), 0.01)
    hi.apply_translation([0.0, 0.0, 0.01])
    res = _slice(trimesh.util.concatenate([lo, hi]), preset)
    warn = _gap(res, Severity.WARN)
    assert [f.k for f in warn] == [0, 5], [f.message for f in _gap(res)]
    assert "on layers 0–4" in warn[0].message and "on layers 5–9" in warn[1].message
    assert sorted(f.k for f in _gap(res, Severity.INFO)) == [1, 2, 3, 4, 6, 7, 8, 9]


# --------------------------------------------------------------------------------------------- readers of one layer
def _run_flags(ks, xy=(-0.047, 0.001)):
    gls = [_gl(k, strokes=[A], share=0.0, factor=None) for k in ks]
    for g in gls:
        g.worst_xy = xy
    return W._gap_flags([(g, Severity.WARN, f"k={g.k}: of the 1 gap(s) of the pattern here, one-trace strokes "
                          "(55 µm) close 1 more") for g in gls])


def _bore(k0, k1):
    return [{"kind": "bore", "k0": k0, "k1": k1, "status": "widened", "where_um": [-47.0, 0.0], "width_um": 29.0,
             "after_um": 34.5, "wall_um": 57.8, "outer_um": 150.0, "text": "keeps the bore"}]


@pytest.mark.tier0
def test_the_bore_fold_reads_each_layers_own_warning():
    """`elements.fold_gaps` on a run gives what it gave when every layer warned: the same layers in the bore's line,
    the same folded lines, the same count."""
    from ajslice.optimize import elements as EL
    prof = _profile("300")
    run = _run_flags(range(181, 190))
    assert [f.severity for f in run].count(Severity.WARN) == 1
    per_layer = [Flag(Severity.WARN, "GAP", f.ajslice_layer_warning, k=f.k, xy_mm=f.xy_mm) for f in run]
    got = {}
    for name, flags in (("run", run), ("per_layer", per_layer)):
        plan = BuildPlan(name="T", profile=prof, cal_box_mm=None)
        plan.flags = list(flags)
        judged = _bore(181, 234)
        n = EL.fold_gaps(judged, plan, prof)
        got[name] = (n, judged[0]["text"], judged[0]["gap_layers"],
                     [(f.k, f.severity, f.message) for f in plan.flags])
    assert got["run"] == got["per_layer"]
    assert got["run"][0] == 9 and got["run"][2] == list(range(181, 190))


@pytest.mark.tier0
def test_a_run_folded_in_part_warns_on_its_other_layers():
    """The bore covers layers 181–185 of a run 181–189: those fold; 186–189 warn each on its own, as before."""
    from ajslice.optimize import elements as EL
    prof = _profile("300")
    plan = BuildPlan(name="T", profile=prof, cal_box_mm=None)
    plan.flags = _run_flags(range(181, 190))
    judged = _bore(181, 185)
    assert EL.fold_gaps(judged, plan, prof) == 5
    assert judged[0]["gap_layers"] == [181, 182, 183, 184, 185]
    warn = [f for f in plan.flags if f.severity == Severity.WARN]
    assert [f.k for f in warn] == [186, 187, 188, 189]
    assert all(f.message.endswith("close 1 more — the pattern is not kept") for f in warn)


@pytest.mark.parametrize("preset", PRESETS)
def test_the_design_loss_count_stays_one_per_layer(preset):
    """*Find a size*'s check slice counts the layers that lose a gap: every layer of the run, as before."""
    from ajslice.optimize import find_size as FS
    xs = (0.05, 0.1, 0.15)
    out = FS.designed_check(_plate(xs, xs, 0.02), _profile(preset), {"target_height_mm": 0.02, "max_width_mm": 1.0})
    assert out["losses"].get("GAP") == 10, out["losses"]
