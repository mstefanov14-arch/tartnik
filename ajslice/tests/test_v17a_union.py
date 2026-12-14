"""1.7a A2 (1.7a): a geometry error ends the run and writes nothing.

`SYNTH_v170_corner` x1 at preset 300-LFP (380 µm) stopped the whole optimizer run in the offer gate's slice of its
4th design: `slicer/widen.py thin_wall_pieces → unary_union` raised GEOS's "TopologyException: side location conflict"
on a bead cover holding a self-intersecting part, and the designs already made were lost.

(a) widen's unions are robust: only when GEOS fails are the parts made valid and put on 0.1 µm grid
    (`optimize.pins.SNAP_MM`), the grid not kept; where GEOS works the result is the same object GEOS gives.
(b) one design's error is a defect of that design: the run goes on, the others are offered and written.

The cover below is two of the four parts of the failing cover's self-intersecting MultiPolygon (captured from the
synthetic fixture's run, ours), the smallest piece of it that still fails alone.  Numbers are (ours).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import shapely
import shapely.errors
from shapely.geometry import Point, box

import pytest

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import OpReport, SectionStack
from ajslice.optimize.stack import derive
from ajslice.slicer import widen as W

#: two parts of the bead cover on which the corner link's run stopped (ours, from SYNTH_v170_corner x1, 300-LFP)
ROW_D_COVER_HEX = (
    "010600000002000000010300000002000000070000007FF12DC20C7CA4BF4BDBE2D56662CCBF2A8FECB8D435AEBFA8F316C04D62CCBF"
    "7F267004AC23B0BF393426F13E55CCBF8F7355A85AD1AFBFB2D5DE58B054CCBFBC58590252F7ACBF1A9D9CF55062CCBF8AF12DC20C7C"
    "A4BF4BDBE2D56662CCBF7FF12DC20C7CA4BF4BDBE2D56662CCBF0A000000061336C1855A96BFCC71E1F3D142CDBF58C5B9386E4793BF"
    "D5C6EAB08B42CDBF9ADD510A80DA91BF3AAB7874EEC2CCBFD85F244859BD91BFFA2E0FC45C9ECCBFF3A9FB4BD65D91BF8E782C468562"
    "CCBF7FF12DC20C7CA4BF4BDBE2D56662CCBFBFCAE84E5F79A1BF08726E67C776CCBFB80E069370319DBF09099F71F3B2CCBF19D98295"
    "2EF597BF47A27C624314CDBF061336C1855A96BFCC71E1F3D142CDBF0103000000010000000B000000D22167946399BBBFAA083AA4BD"
    "C1D3BFB5EB8FA4764FB6BFAA083AA4BDC1D3BFB5EB8FA4764FB6BF3995A64A6FC7D3BF8DC277A5E963BDBF8C0FFA443860D5BFD60EE1"
    "7B917ABDBFB72748BBA25FD5BFD4536FB49753BDBF2135B7EC2701D5BFDA945A8C0406BDBF4469FE2144A4D4BF7FD956CFBC92BCBFFC"
    "D2A4A8F249D4BFB46D471B70FABBBF73B38388D9F2D3BF0D08AC798AA8BBBF45FF02B8B3CED3BFD22167946399BBBFAA083AA4BDC1D3BF")


H = 0.002


def _app_profile() -> ProcessProfile:
    """The usual values at preset 300 (droplet 30 µm, layer 2 µm, critical 40°)."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _cover():
    return shapely.from_wkb(bytes.fromhex(ROW_D_COVER_HEX))


def _on_snap_grid(g) -> bool:
    from ajslice.optimize.pins import SNAP_MM
    xy = shapely.get_coordinates(g)
    return bool(len(xy)) and all(abs(v - round(v / SNAP_MM) * SNAP_MM) < 1e-12 for v in xy.ravel())


# ------------------------------------------------------------------------------------------- (a) the union
def test_the_row_d_cover_still_stops_geos_as_it_is():
    """The fixture is the failure: GEOS's own union refuses it (so the tests below test the fallback)."""
    g = _cover()
    assert not g.is_valid and "Self-intersection" in shapely.is_valid_reason(g)
    with pytest.raises(shapely.errors.GEOSException, match="side location conflict"):
        shapely.union_all([g])
    with pytest.raises(shapely.errors.GEOSException):  # the grid alone is not enough here (why make_valid first)
        from ajslice.optimize.pins import SNAP_MM
        shapely.set_precision(g, SNAP_MM)


def test_union_of_the_row_d_cover_goes_through_on_the_grid():
    g = _cover()
    u = W._union([g])
    assert u.is_valid and not u.is_empty and u.geom_type in ("Polygon", "MultiPolygon")
    assert _on_snap_grid(u) and shapely.get_precision(u) == 0.0      # the grid itself not kept
    ref = shapely.make_valid(g).area                   # what the cover covers, GEOS's own repair (ours: 364.2 µm²)
    assert abs(u.area - ref) <= 0.01 * ref             # ours: 362.7 µm², 0.4 % under it (the grid's step)


def test_the_uncovered_part_of_a_section_under_the_row_d_cover():
    g = _cover()
    P = box(-0.13, -0.35, 0.0, -0.2)                   # a section around the cover (its corners on the grid; the
    assert P.contains(shapely.make_valid(g).envelope)  # cover's hole reaches past its shell)
    with pytest.raises(shapely.errors.GEOSException):
        P.difference(shapely.union_all([g]))
    miss = W._uncovered(P, [g])
    assert miss.is_valid and not miss.is_empty
    assert abs(miss.area + W._union([g]).area - P.area) <= 1e-9 * P.area     # what is not covered, and no more
    assert W._uncovered(P, []) is P                    # no cover: the section itself, as before


def test_where_geos_works_nothing_changes():
    """The fallback runs only on GEOS's exception: the same geometry as `unary_union` / `difference` give."""
    from shapely.ops import unary_union
    parts = [Point(0, 0).buffer(0.03), box(0.01, -0.01, 0.07, 0.01), Point(0.05, 0.0).buffer(0.02, quad_segs=8),
             box(0.2, 0.2, 0.21, 0.24)]
    assert shapely.equals_exact(W._union(parts), unary_union(parts), tolerance=0.0)
    assert shapely.equals_exact(W._union(iter(parts)), unary_union(parts), tolerance=0.0)   # (any iterable)
    P = box(-0.05, -0.05, 0.1, 0.05)
    assert shapely.equals_exact(W._uncovered(P, parts), P.difference(unary_union(parts)), tolerance=0.0)
    assert not _on_snap_grid(W._union(parts))          # (the curved outlines are not on the grid: nothing snapped)


def test_thin_walls_found_when_geos_stops_on_every_cover(monkeypatch):
    """The slice of a block with a thin arm (a thin wall joined to a wide section: what `find_thin_walls` looks for),
    with GEOS's union failing on every input off the 0.1 µm grid: the slice goes through, and the thin walls are the
    ones GEOS working finds (ours: 3 walls; their area within the grid's step)."""
    from shapely.ops import unary_union as real
    from ajslice.pipeline import slice_sections
    p = _app_profile()
    t = 0.4 * p.line_width_mm
    g = shapely.union_all([box(0.0, 0.0, 0.3, 0.3).difference(Point(0.15, 0.15).buffer(0.03, quad_segs=32)),
                           box(-0.3, 0.2, 0.0, 0.2 + t)])
    st = SectionStack([g] * 3, [(k + 0.5) * H for k in range(3)], H, "SYNTH_block_and_arm")
    want = slice_sections(st, p, name="t").summary()["widened"]
    assert want.get("thin_walls")
    calls = []

    def flaky(geoms, *a, **k):
        geoms = list(geoms)
        calls.append(all(_on_snap_grid(x) for x in geoms if not x.is_empty))
        if not calls[-1]:
            raise shapely.errors.GEOSException("TopologyException: side location conflict at 0 0")
        return real(geoms, *a, **k)
    monkeypatch.setattr(W, "unary_union", flaky)
    got = slice_sections(st, p, name="t").summary()["widened"]
    assert False in calls and True in calls            # GEOS stopped, and the grid's retry went through
    assert got["thin_walls"] == want["thin_walls"] and got["thin_wall_layers"] == want["thin_wall_layers"]
    assert got["thin_wall_paths"] == want["thin_wall_paths"]
    assert abs(got["thin_wall_area_mm2"] - want["thin_wall_area_mm2"]) <= 0.01 * want["thin_wall_area_mm2"]


# ------------------------------------------------------------------------------------------- (b) the run


def _mushroom() -> SectionStack:
    """SYNTHETIC: a flat cap on a stem (fails as built; the repair makes it print — test_v11_core3d's case)."""
    secs = [Point(0, 0).buffer(0.06, quad_segs=32)] * 40 + [Point(0, 0).buffer(0.10, quad_segs=32)] * 20
    return SectionStack(list(secs), [(k + 0.5) * H for k in range(len(secs))], H, "SYNTH_mushroom_cap")


def _pad_op(x: float):
    def op(stack, profile, **kw):                      # a stand-in operator: a pad far away on the substrate
        secs = list(stack.sections)
        secs[0] = shapely.union_all([secs[0], box(x, x, x + 0.1, x + 0.1)])
        return derive(stack, sections=secs, op="widen_below", params={"mode": "solid", "x": x}), \
            OpReport(op="widen_below", params={"mode": "solid", "x": x}, summary=f"a pad at {x}", added_mm3=0.0)
    return op


def _column_op(stack, profile, **kw):
    """A stand-in operator: the stem as wide as the cap (a column; inside the original's outline)."""
    secs = [Point(0, 0).buffer(0.10, quad_segs=32)] * stack.n_layers
    return derive(stack, sections=secs, op="widen_below", params={"mode": "column"}), \
        OpReport(op="widen_below", params={"mode": "column"}, summary="a column", added_mm3=0.0)


@pytest.fixture
def two_chains(monkeypatch):
    import ajslice.optimize.candidates as C
    monkeypatch.setattr(C, "available_ops", lambda: ({"opA": _pad_op(0.5), "opB": _column_op}, {"fake": "ok"}))
    monkeypatch.setattr(C, "_chains", lambda *a, **k: [("Design A", [("opA", {})]), ("Design B", [("opB", {})])])
    return C


def _fails_once(monkeypatch, C, attr: str):
    if attr == "compare":                              # (`_optimize` imports it from metrics when it runs)
        import ajslice.optimize.metrics as C
    real = getattr(C, attr)
    seen = []

    def flaky(*a, **k):
        seen.append(1)
        if len(seen) == 1:
            raise shapely.errors.GEOSException("TopologyException: side location conflict at -0.04 -0.22")
        return real(*a, **k)
    monkeypatch.setattr(C, attr, flaky)
    return seen


def test_without_an_error_both_designs_are_offered(two_chains):
    """The reference run: both stand-in chains give a design."""
    out = two_chains.optimize(_mushroom(), _app_profile(), intent="preserve", max_candidates=3)
    assert len(out) == 2 and not any(s.get("reason") == "defect" for s in out.skipped)


@pytest.mark.parametrize("where", ["stl_gate", "compare"])
def test_one_designs_geometry_error_leaves_the_other_designs_written(two_chains, monkeypatch, tmp_path, where):
    """GEOS fails in the first design (its offer gate's slice, as row D; or its scoring): the run goes on, the other
    design is offered and written, and the first is named a defect in the notes and the skipped records."""
    C = two_chains
    seen = _fails_once(monkeypatch, C, where)
    out = C.optimize(_mushroom(), _app_profile(), intent="preserve", max_candidates=3)
    assert seen and len(out) == 1
    d = [s for s in out.skipped if s.get("reason") == "defect"]
    assert len(d) == 1 and d[0]["text"].startswith(d[0]["chain"] + ": not offered — the geometry library failed")
    assert "side location conflict" in d[0]["text"] and "a defect, not a reason about the design" in d[0]["text"]
    assert d[0]["text"] in out.notes
    paths = C.save_candidate(out[0], tmp_path / "out")
    for k in ("lsp", "plan_json", "summary_json"):
        assert paths[k] and (tmp_path / "out").joinpath(paths[k]).is_file()


def test_a_cancel_still_ends_the_run(two_chains, monkeypatch):
    """The user's cancel is not a design's defect: it still stops the run."""
    from ajslice.progress import Cancelled
    C = two_chains

    def cancel(*a, **k):
        raise Cancelled("optimizer cancelled by the user")
    import ajslice.optimize.metrics as M
    monkeypatch.setattr(M, "compare", cancel)
    with pytest.raises(Cancelled):
        C.optimize(_mushroom(), _app_profile(), intent="preserve", max_candidates=3, cancel=lambda: False)


# 2026-11-23 (a gate run's middle tier): the retry's grid is written in the slicer and not imported from the optimizer
def test_the_retry_grid_is_the_pins_grid_and_the_slicer_does_not_import_the_optimizer_for_it():
    """`widen.GRID_MM` equals `optimize.pins.SNAP_MM` (one grid, 0.1 µm), and `slicer/widen.py` does not import
    `optimize.pins` (the cache's slice key would then follow every change to the pins: test_v17_t1)."""
    import inspect
    from ajslice.optimize import pins
    from ajslice.slicer import widen
    assert widen.GRID_MM == pins.SNAP_MM == 1e-4
    src = inspect.getsource(widen)
    assert "import pins" not in src and "optimize.pins import" not in src
