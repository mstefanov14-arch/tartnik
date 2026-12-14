"""1.9: one GAP warning per run of consecutive layers that narrow the same gaps below the clearance.

Since the first 1.9 change a run of layers that close the same gaps gets one GAP warning, on its first layer, naming
the run's layers (`test_v19_gap_runs.py`).  Gaps that are narrowed below the clearance but stay open now fold the same
way: a run of consecutive layers on which each narrowed gap overlaps one of the layer below's narrowed gaps with
positive area, and that warn of nothing else (no gap the strokes close, printed-over gaps under 5 % of the layer, no
merged lines), gets ONE warning, on its first layer; each other layer of the run keeps its own facts as an INFO, with
the run's first and last layer and its own warning as facts.  A run is of one kind: a layer that both closes and
narrows gaps warns on its own, and a gap that narrows on one layer and closes on the next starts a new warning.  A run
of closed gaps is unchanged.

Geometry: SYNTHETIC thin rings built in code (a Ø76 µm hole in a 34 µm wall: the one trace along the wall narrows the
hole below the clearance without closing it), at preset 300 and 300-LFP."""
from __future__ import annotations

import pytest
import trimesh
from shapely.geometry import Point, box

from ajslice import pipeline
from ajslice.baseline import _profile
from ajslice.model import Severity
from ajslice.slicer import widen as W

from ._extrude import extrude

PRESETS = ("300", "300-LFP")
HOLE_UM, WALL_UM = 76.0, 34.0         # the trace narrows the hole to about 55 µm: under both clearances, over the min trace


def _ring(cx: float, h_mm: float):
    """A SYNTHETIC ring, `h_mm` tall, centred at (cx, 0) mm: a Ø76 µm hole in a 34 µm wall."""
    ri = HOLE_UM / 2000.0
    ro = ri + WALL_UM / 1000.0
    return extrude(Point(cx, 0.0).buffer(ro, 64).difference(Point(cx, 0.0).buffer(ri, 64)), h_mm)


def _slice(mesh, preset):
    return pipeline.slice_mesh_obj(mesh, _profile(preset), workers=1)


def _gap(res, sev=None):
    return [f for f in res.plan.flags if f.code == "GAP" and (sev is None or f.severity == sev)]


# --------------------------------------------------------------------------------------------- the flags themselves
def _gl(k, narrow=(), closed=0, strokes=(), gaps=(), share=0.0, merged=0, factor=2.0):
    """A GapLayer: `narrow` = gaps narrowed below the clearance (outlines), `strokes` closed by the one-trace strokes,
    `gaps` printed over (`share` of the layer)."""
    return W.GapLayer(k, checked=closed + len(narrow), closed=closed, narrow=len(narrow), keep_factor=factor,
                      worst_xy=(0.0, 0.0), filled=closed - len(strokes), closed_share=share, merged=merged,
                      filled_gaps=list(gaps), stroke_gaps=list(strokes), narrow_gaps=list(narrow))


def _found(gls):
    return [(g, Severity.WARN, f"k={g.k}: facts of layer {g.k}") for g in gls]


A = box(0.0, 0.0, 0.01, 0.01)
A2 = box(0.002, 0.002, 0.012, 0.012)          # overlaps A with positive area
TOUCH = box(0.01, 0.0, 0.02, 0.01)            # only touches A
FAR = box(0.1, 0.1, 0.11, 0.11)


@pytest.mark.tier0
def test_a_run_of_the_same_narrowed_gaps_warns_once_naming_its_layers():
    out = W._gap_flags(_found([_gl(72, narrow=[A]), _gl(73, narrow=[A2], factor=3.0), _gl(74, narrow=[A]),
                               _gl(75, narrow=[A2])]))
    assert [(f.k, f.severity) for f in out] == [(72, Severity.WARN), (73, Severity.INFO), (74, Severity.INFO),
                                                (75, Severity.INFO)]
    assert out[0].message.startswith(
        "k=72: facts of layer 72 — the pattern is not kept on layers 72–75 (the same gaps narrow below the clearance "
        "on each, no new one: one warning for the run); ×3 this size keeps them open"), out[0].message
    assert out[1].message.startswith("k=73: facts of layer 73 — no new gap narrows here (layers 72–75: one warning, "
                                     "on layer 72)")
    for f in out:                                      # the run and each layer's own warning, as facts
        assert f.ajslice_gap_run == (72, 75)
        assert f.ajslice_layer_warning.startswith(f"k={f.k}: facts of layer {f.k} — the pattern is not kept")
        assert " close" not in f.ajslice_layer_warning     # what the bore fold reads: the layer narrows, not closes


@pytest.mark.tier0
def test_printed_over_slivers_under_the_share_do_not_break_a_narrowed_run():
    """A printed-over hole under 5 % of the layer is information (as on the tilt20 solid design's layers 72–75)."""
    s1, s2 = box(0.05, 0.05, 0.051, 0.051), box(0.07, 0.03, 0.071, 0.031)
    out = W._gap_flags(_found([_gl(1, narrow=[A], closed=1, gaps=[s1], share=0.001),
                               _gl(2, narrow=[A2], closed=1, gaps=[s2], share=0.001)]))
    assert [(f.k, f.severity) for f in out] == [(1, Severity.WARN), (2, Severity.INFO)]
    assert out[0].ajslice_gap_run == (1, 2)


@pytest.mark.tier0
def test_what_breaks_a_narrowed_run():
    # a gap that only touches, a gap elsewhere, a layer missing, a new narrowed gap beside the old one, merged lines,
    # printed-over gaps at 5 % or more (then they are the warning too), a narrowed gap without an outline
    cases = [
        [_gl(1, narrow=[A]), _gl(2, narrow=[TOUCH])],
        [_gl(1, narrow=[A]), _gl(2, narrow=[FAR])],
        [_gl(1, narrow=[A]), _gl(3, narrow=[A])],
        [_gl(1, narrow=[A]), _gl(2, narrow=[A, FAR])],
        [_gl(1, narrow=[A]), _gl(2, narrow=[A], merged=2)],
        [_gl(1, narrow=[A]), _gl(2, narrow=[A], closed=1, gaps=[FAR], share=0.06)],
        [_gl(1, narrow=[A]), W.GapLayer(2, checked=1, closed=0, narrow=1, keep_factor=2.0, worst_xy=(0.0, 0.0))],
    ]
    for gls in cases:
        out = W._gap_flags(_found(gls))
        assert all(f.severity == Severity.WARN for f in out), [f.message for f in out]
        assert all(not hasattr(f, "ajslice_gap_run") for f in out)
        assert [f.message for f in out] == [W._layer_text(g, Severity.WARN, f"k={g.k}: facts of layer {g.k}")
                                            for g in gls]


@pytest.mark.tier0
def test_a_run_is_of_one_kind():
    """A gap that narrows, then closes (and the reverse), and a layer that both closes and narrows gaps: each a
    warning of its own."""
    cases = [
        [_gl(1, narrow=[A]), _gl(2, strokes=[A2], closed=1)],
        [_gl(1, strokes=[A], closed=1), _gl(2, narrow=[A2])],
        [_gl(1, narrow=[A], strokes=[FAR], closed=1), _gl(2, narrow=[A2], strokes=[FAR], closed=1)],
    ]
    for gls in cases:
        out = W._gap_flags(_found(gls))
        assert [f.severity for f in out] == [Severity.WARN, Severity.WARN], [f.message for f in out]
        assert all(not hasattr(f, "ajslice_gap_run") for f in out)


@pytest.mark.tier0
def test_a_closed_gap_run_is_unchanged():
    """The run of closed gaps of the first 1.9 change: the same flags, word for word, whether or not its layers also
    carry narrowed-gap outlines of nothing (none narrowed)."""
    gls = [_gl(4, gaps=[A], closed=1, share=0.1), _gl(5, gaps=[A2], closed=1, share=0.1, factor=3.0),
           _gl(6, gaps=[A], closed=1, share=0.1)]
    out = W._gap_flags(_found(gls))
    assert [(f.k, f.severity) for f in out] == [(4, Severity.WARN), (5, Severity.INFO), (6, Severity.INFO)]
    assert out[0].message == ("k=4: facts of layer 4 — the pattern is not kept on layers 4–6 (the same gaps close on "
                              "each, no new one: one warning for the run); ×3 this size keeps them open (est., ours)")
    assert out[1].message == ("k=5: facts of layer 5 — no new gap closes here (layers 4–6: one warning, on layer 4); "
                              "×3 this size keeps them open (est., ours)")
    assert all(f.ajslice_gap_run == (4, 6) for f in out)


# --------------------------------------------------------------------------------------------- sliced rings
@pytest.mark.parametrize("preset", PRESETS)
def test_a_ring_whose_hole_is_narrowed_warns_once(preset):
    """Ten layers of the same narrowed hole (a GAP warning on each layer before): one warning on the first layer, naming
    layers 0–9, and nine INFO lines with the run facts; no FAIL."""
    res = _slice(_ring(0.0, 0.02), preset)
    n = len(res.plan.layers)
    assert n == 10
    assert res.widen["gaps_narrowed"] == n and res.widen["gaps_closed"] == 0
    warn, info = _gap(res, Severity.WARN), _gap(res, Severity.INFO)
    assert [f.k for f in warn] == [0] and sorted(f.k for f in info) == list(range(1, n))
    assert f"the pattern is not kept on layers 0–{n - 1} (the same gaps narrow below the clearance" in warn[0].message
    for f in warn + info:
        assert f.ajslice_gap_run == (0, n - 1)
        assert "1 narrow below the" in f.ajslice_layer_warning and " close" not in f.ajslice_layer_warning
    for f in info:
        assert f"no new gap narrows here (layers 0–{n - 1}: one warning, on layer 0)" in f.message
        assert f.ajslice_layer_warning == f.message.split(" — no new gap")[0] + " — the pattern is not kept" \
            + f.message.split("one warning, on layer 0)")[1]
    st = {s.k: s for s in res.layer_status()}
    assert st[0].severity == "warn" and "GAP" in st[0].codes
    assert all(st[k].severity in ("ok", "info") for k in range(1, n))
    assert not [f for f in res.plan.flags if f.severity == Severity.FAIL]


@pytest.mark.parametrize("preset", PRESETS)
def test_two_rings_one_above_the_other_elsewhere_warn_once_each(preset):
    """A ring at the left (layers 0–4), then one at the right (5–9): two runs, two warnings."""
    lo = _ring(0.0, 0.01)
    hi = _ring(0.4, 0.01)
    hi.apply_translation([0.0, 0.0, 0.01])
    res = _slice(trimesh.util.concatenate([lo, hi]), preset)
    warn = _gap(res, Severity.WARN)
    assert [f.k for f in warn] == [0, 5], [f.message for f in _gap(res)]
    assert "on layers 0–4" in warn[0].message and "on layers 5–9" in warn[1].message
    assert sorted(f.k for f in _gap(res, Severity.INFO)) == [1, 2, 3, 4, 6, 7, 8, 9]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_design_loss_count_stays_one_per_layer(preset):
    """*Find a size*'s check slice counts the layers that lose a gap: every layer of the narrowed run, as before."""
    from ajslice.optimize import find_size as FS
    out = FS.designed_check(_ring(0.0, 0.02), _profile(preset), {"target_height_mm": 0.02, "max_width_mm": 1.0})
    assert out["losses"].get("GAP") == 10, out["losses"]
