"""1.7a A9: nothing is dropped from a layer without a flag; the union's fallback is guarded.

Q. `SYNTH_v160_gear` sliced 100 µm tall at 300: its 16 teeth are narrower than one printed line (≈36 µm across at the
   widest, ours) and lie outside the fill's outline, which runs half a line inside the contour (D2).  No bead or drop
   reaches them and `find_thin_walls` does not take them (each is a wedge: mean width 0.45 of its widest, under
   `THIN_WALL_MIN_FULLNESS`), so 16.8 % of every layer's section was left unprinted with no flag (Part I §9.3; ours,
   `preview.coverage`).  Rule P-9: never dropped silently.  The fix is a FLAG, not material: a layer whose section is
   left under no bead or drop beyond `UNCOVERED_WARN_SHARE` gets a WARN SUBTRACE with the area, the share and the
   place.  No path, drop or column changes.
Y. `widen._union` / `_uncovered` retry a failed GEOS call on the 0.1 µm grid (A2, row D); the retry's own calls
   (`make_valid`, `union_all`, `set_precision`, the difference) were not guarded: a second error came out as a bare
   GEOS message that did not say the grid retry had been tried.  Now it is one GEOS error naming both failures, and
   the optimizer's design-level catch names that design a defect with that reason (as A2 intended).
Numbers are (ours).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

from pathlib import Path

import shapely
import shapely.errors
from shapely.geometry import Point, box

import pytest

from ajslice.model import ProcessProfile, Severity
from ajslice.slicer import widen as W

ROOT = Path(__file__).resolve().parents[2]
GEAR = ROOT / "fixtures" / "synthetic_v160" / "SYNTH_v160_gear.stl"
H = 0.002


def _app_profile() -> ProcessProfile:
    """The usual values at preset 300 (droplet 30 µm, layer 2 µm, critical 40°)."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _uncovered_flags(plan, k=None):
    return [f for f in plan.flags if f.code == "SUBTRACE" and "under no bead or drop" in f.message
            and (k is None or f.k == k)]


@pytest.fixture(scope="module")
def gear():
    from ajslice.pipeline import slice_stl
    return slice_stl(str(GEAR), _app_profile(), target_height_mm=0.1, workers=1)


# ------------------------------------------------------------------------------------------------ Q: the flag
def test_gear_teeth_left_unprinted_are_flagged_with_area_and_place(gear):
    plan = gear.plan
    assert len(plan.layers) == 50
    for L in plan.layers:
        fl = _uncovered_flags(plan, L.k)
        assert len(fl) == 1, L.k
        f = fl[0]
        assert f.severity == Severity.WARN
        design = sum(P.area for P in L.polygons)
        left = sum(p.area for p in L.uncovered_left)
        assert 0.15 * design < left < 0.18 * design      # ours: 24,0xx µm² of 144,234 µm² (16.7 %)
        assert f"{left * 1e6:,.0f} µm²" in f.message and "16.7%" in f.message
        assert len(L.uncovered_left) == 16                 # the 16 teeth
        assert all(W.strip_width(q) >= W.UNCOVERED_MIN_WIDTH_DROPLETS * 0.030 for q in L.uncovered_left)
        assert "≈21 µm wide" in f.message                  # (ours)
        assert f.xy_mm is not None
        x, y = f.xy_mm                                     # the place: in the section, under no bead
        assert any(P.buffer(1e-6).contains(Point(x, y)) for P in L.polygons)
        assert any(q.buffer(1e-6).contains(Point(x, y)) for q in L.uncovered_left)


def test_the_flag_agrees_with_the_preview_coverage_on_layer_10(gear):
    """The slicer's own sum (beads of the line width, drops) against the preview's deposited geometry (Part I §9.3's
    16.8 %): within half a point of share (ours: 16.7 % vs 16.8 %; the preview's bead model is its own)."""
    from ajslice.preview.coverage import layer_coverage
    plan = gear.plan
    cov = layer_coverage(plan, 10)
    prev = 1.0 - cov.coverage
    L = plan.layers[10]
    mine = sum(p.area for p in L.uncovered_left) / sum(P.area for P in L.polygons)
    assert 0.16 < prev < 0.175 and abs(mine - prev) < 0.005


def test_the_flag_adds_no_material(gear):
    """The teeth are not traced: layer 10 keeps its outline, its hole outline and its two raster zones, no drop."""
    plan = gear.plan
    ids = sorted(q.id for q in plan.paths if q.k == 10)
    assert ids == ["F10_0_0", "F10_0_1", "H10_0_0", "O10_0"]
    assert not any(q.id.startswith("N") for q in plan.paths)
    assert not plan.columns


def test_a_fully_printed_section_gets_no_such_flag():
    """A 300 × 200 µm block with a round hole: its corners leave only bead-corner slivers (ours: under 1 %)."""
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    g = box(0.0, 0.0, 0.3, 0.2).difference(Point(0.15, 0.1).buffer(0.04, quad_segs=32))
    st = SectionStack([g] * 3, [(k + 0.5) * H for k in range(3)], H, "SYNTH_block_hole")
    plan = slice_sections(st, _app_profile(), name="t").plan
    assert not _uncovered_flags(plan)
    for L in plan.layers:
        left = sum(p.area for p in (L.uncovered_left or []))
        assert left < W.UNCOVERED_WARN_SHARE * sum(P.area for P in L.polygons)


def test_the_share_decides(monkeypatch):
    """Exactly at the share: flagged; just under it: not (the flag reads the layer's pieces, nothing else)."""
    from ajslice.model import SliceLayer
    p = _app_profile()
    sec = box(0.0, 0.0, 1.0, 1.0)                       # 1 mm²
    s = W.UNCOVERED_WARN_SHARE
    at = SliceLayer(k=3, z_mm=0.007, polygons=[sec])
    at.uncovered_left = [box(0.0, 0.0, s, 1.0)]                            # s of the section, s mm wide
    under = SliceLayer(k=4, z_mm=0.009, polygons=[sec])
    under.uncovered_left = [box(0.0, 0.0, 0.99 * s, 1.0)]
    none = SliceLayer(k=5, z_mm=0.011, polygons=[sec])                     # never searched: no attribute
    fl = [f for f in W.thin_wall_flags([at, under, none], p) if "under no bead or drop" in f.message]
    assert [f.k for f in fl] == [3]


def test_strips_along_the_beads_edge_do_not_count():
    """Pieces narrower than `UNCOVERED_MIN_WIDTH_DROPLETS` droplets (mean width) are the bead's own edge: 40 strips
    5 µm wide over 20 % of the section give no flag; one 20 µm-wide piece of the same area does."""
    from ajslice.model import SliceLayer
    p = _app_profile()
    assert abs(W.UNCOVERED_MIN_WIDTH_DROPLETS * p.droplet_mm - 0.015) < 1e-12     # 15 µm at preset 300
    sec = box(0.0, 0.0, 0.2, 0.2)                       # 0.04 mm²
    strips = SliceLayer(k=1, z_mm=0.003, polygons=[sec])
    strips.uncovered_left = [box(0.005 * i, 0.0, 0.005 * i + 0.005, 0.04) for i in range(40)]   # 0.008 mm², 20 %
    wide = SliceLayer(k=2, z_mm=0.005, polygons=[sec])
    wide.uncovered_left = [box(0.0, 0.0, 0.02, 0.4)]                                 # 0.008 mm², 20 µm wide
    fl = [f for f in W.thin_wall_flags([strips, wide], p) if "under no bead or drop" in f.message]
    assert [f.k for f in fl] == [2] and "≈20 µm wide" in fl[0].message


def test_the_share_is_in_the_assumptions_table():
    from ajslice.assumptions import find
    a = find("UNCOVERED_WARN_SHARE")
    assert a is not None and a.module == "ajslice.slicer.widen" and a.unit == "%"
    assert abs(a.value() - 100 * W.UNCOVERED_WARN_SHARE) < 1e-9          # (the table shows a share in %)
    b = find("UNCOVERED_MIN_WIDTH_DROPLETS")
    assert b is not None and b.value() == W.UNCOVERED_MIN_WIDTH_DROPLETS and "[ASSUMED" in b.source
    assert "[ASSUMED]" in a.source


# ------------------------------------------------------------------------------------------------ Y: the fallback
def _always_fails(monkeypatch, msg="TopologyException: side location conflict at 0 0"):
    calls = []

    def bad(geoms, *a, **k):
        calls.append(1)
        raise shapely.errors.GEOSException(msg)
    monkeypatch.setattr(W, "unary_union", bad)
    return calls


def test_a_second_error_in_the_union_names_both(monkeypatch):
    calls = _always_fails(monkeypatch)
    with pytest.raises(shapely.errors.GEOSException) as ei:
        W._union([Point(0, 0).buffer(0.03), box(0.01, -0.01, 0.07, 0.01)])
    assert len(calls) == 2                              # GEOS, then the grid's retry
    msg = str(ei.value)
    assert "\n" not in msg and msg.startswith("TopologyException: side location conflict at 0 0")
    assert "again on the 0.1 µm grid" in msg
    assert isinstance(ei.value.__cause__, shapely.errors.GEOSException)


def test_a_second_error_in_the_difference_names_both(monkeypatch):
    real = shapely.Polygon.difference
    seen = []

    def bad(self, other, *a, **k):
        seen.append(1)
        raise shapely.errors.GEOSException("TopologyException: unable to assign free hole to a shell")
    monkeypatch.setattr(shapely.Polygon, "difference", bad)
    with pytest.raises(shapely.errors.GEOSException) as ei:
        W._uncovered(box(-0.05, -0.05, 0.1, 0.05), [Point(0, 0).buffer(0.03)])
    monkeypatch.setattr(shapely.Polygon, "difference", real)
    assert len(seen) == 2
    msg = str(ei.value)
    assert "\n" not in msg and "unable to assign free hole" in msg and "again on the 0.1 µm grid" in msg


def test_a_union_that_failed_twice_is_not_retried_a_third_time(monkeypatch):
    """`_uncovered` over a cover whose union already failed on the grid: the same error, no third attempt."""
    calls = _always_fails(monkeypatch)
    with pytest.raises(shapely.errors.GEOSException) as ei:
        W._uncovered(box(-0.05, -0.05, 0.1, 0.05), [Point(0, 0).buffer(0.03)])
    assert len(calls) == 2 and str(ei.value).count("again on the 0.1 µm grid") == 1


def test_an_error_inside_the_grid_step_names_both(monkeypatch):
    """The grid step's own calls (make_valid's union, set_precision) are inside the guard too."""
    _always_fails(monkeypatch)

    def bad_prec(*a, **k):
        raise shapely.errors.GEOSException("IllegalArgumentException: precision failed")
    monkeypatch.setattr(W.shapely, "set_precision", bad_prec)
    with pytest.raises(shapely.errors.GEOSException) as ei:
        W._union([box(0, 0, 1, 1)])
    msg = str(ei.value)
    assert msg.startswith("TopologyException: side location conflict") and "precision failed" in msg


def test_where_the_retry_works_nothing_changes():
    """A2's row-D cover still goes through on the grid (the guard is only on the retry's own failure)."""
    from ajslice.tests.test_v17a_union import _cover
    u = W._union([_cover()])
    assert u.is_valid and not u.is_empty


def test_a_second_error_is_the_designs_defect_with_its_reason(monkeypatch, tmp_path):
    """Through the optimizer (A2's two stand-in designs): the first design's offer-gate slice meets a cover on which
    GEOS fails twice; that design is a defect whose note names both failures; the other is offered and written."""
    import ajslice.optimize.candidates as C
    from ajslice.tests.test_v17a_union import _column_op, _mushroom, _pad_op
    monkeypatch.setattr(C, "available_ops", lambda: ({"opA": _pad_op(0.5), "opB": _column_op}, {"fake": "ok"}))
    monkeypatch.setattr(C, "_chains", lambda *a, **k: [("Design A", [("opA", {})]), ("Design B", [("opB", {})])])
    from shapely.ops import unary_union as real
    state = {"n": 0}
    real_gate = C.stl_gate

    def gate(*a, **k):
        state["n"] += 1
        if state["n"] == 1:                             # the first design's gate: every union fails, also on the grid
            monkeypatch.setattr(W, "unary_union", lambda *x, **y: (_ for _ in ()).throw(
                shapely.errors.GEOSException("TopologyException: side location conflict at -0.04 -0.22")))
            try:
                return W._union([box(0, 0, 1, 1)])
            finally:
                monkeypatch.setattr(W, "unary_union", real)
        return real_gate(*a, **k)
    monkeypatch.setattr(C, "stl_gate", gate)
    out = C.optimize(_mushroom(), _app_profile(), intent="preserve", max_candidates=3)
    assert len(out) == 1
    d = [s for s in out.skipped if s.get("reason") == "defect"]
    assert len(d) == 1 and "the geometry library failed" in d[0]["text"]
    assert "side location conflict" in d[0]["text"] and "again on the 0.1 µm grid" in d[0]["text"]
    paths = C.save_candidate(out[0], tmp_path / "out")
    assert paths["lsp"] and (tmp_path / "out").joinpath(paths["lsp"]).is_file()
