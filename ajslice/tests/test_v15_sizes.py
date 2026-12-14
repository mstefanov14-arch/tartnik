"""
v1.5 items S1, S2, S3 (builder S) — *Find a size* passes only heights that keep the shape, starts clean per model, and
*Optimize for AJ* offers sizes for any model.

Mike 2026-11-09 (item 4): the Benchy asked at 470 µm "passed" at 2 and 12 µm as a single solid circle; (item 6) the
last model's search stayed on screen; 11:51 (item 5): "offer something like a 'true to scale' IE user defined box with
the best fit. And a 'Design-optomized' option for retaining the whole geometry with as larger footprint. And maybe 2
scales in between for the user to define."

Every test is SYNTHETIC (built here or `fixtures/optimizer/synthetic`); the sheet runs a FAKE optimizer in-process.
"""
from __future__ import annotations

import time
import types

import pytest
import shapely
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize import find_size as FS
from ajslice.optimize.contracts import Candidate, SectionStack

from .test_v13_size import FLAT, MUSHROOM, install_fake, open_with, pump, wait  # noqa: F401
from .test_v13_size import p300, qapp, sheet  # noqa: F401  (fixtures)


@pytest.fixture(scope="module")
def mushroom():
    return trimesh.load(str(MUSHROOM))                                 # 20 × 20 × 14 mm as loaded


@pytest.fixture(scope="module")
def mush_ref(mushroom):
    return FS.shape_reference(mushroom)


def _result(items=(), *, original=None):
    from ajslice.optimize.candidates import Candidates
    out = Candidates(list(items), original=original)
    return out


def _disc_stack(n: int, d_mm: float = 0.055) -> SectionStack:
    """A design squeezed to one disc one line across on every layer (the Benchy's 2 µm "solid circle")."""
    return SectionStack(sections=[shapely.Point(0.0, 0.0).buffer(d_mm / 2.0)] * n,
                        z_mm=[(k + 0.5) * 0.002 for k in range(n)], layer_height_mm=0.002)


# --------------------------------------------------------------------------- #
# S1 — a pass keeps the shape
# --------------------------------------------------------------------------- #
def test_a_squeezed_design_fails_the_shape_check_and_a_real_one_passes(mushroom, mush_ref, p300):
    from ajslice.optimize.stack import stack_from_mesh
    kw = {"target_height_mm": 0.012}                                   # 6 layers: the mushroom 17 µm across
    squeezed = _result([Candidate(name="Solid body", intent="solid", ops=[], stack=_disc_stack(6))])
    squeezed.shape = FS.probe_shape(squeezed, mush_ref, mushroom, p300, kw)
    row = FS.probe_row(12.0, squeezed)
    assert squeezed.shape["kept"] < 0.2 and row["ok"] is False and row["shape_lost"]
    assert row["text"].startswith("Shape lost") and "Shape kept:" in row["text"] and "not offered" in row["tip"]
    kw = {"target_height_mm": 0.1}
    real = _result([Candidate(name="Solid support", intent="solid", ops=[],
                              stack=stack_from_mesh(mushroom, p300, **kw))])
    real.shape = FS.probe_shape(real, mush_ref, mushroom, p300, kw)
    row = FS.probe_row(100.0, real)
    assert real.shape["kept"] > 0.95 and row["ok"] is True
    assert row["text"] == f"Printable · Solid support · Shape kept: {FS.pct_text(real.shape['kept'])}"
    assert len(row["text"]) <= 100


def test_shape_not_measured_is_not_a_pass():
    row = FS.probe_row(100.0, _result([Candidate(name="X", intent="solid", ops=[], stack=None)]))
    assert row["ok"] is False and "Shape not measured" in row["text"]


def test_already_prints_passes_under_the_same_check(mushroom, mush_ref, p300):
    """No redesign came back because the model prints as it is: measured on its own layers there — a pass at 100 µm,
    shape lost at one layer (a mid-height cut of a mushroom is only its stem)."""
    for h_um, ok in ((100.0, True), (2.0, False)):
        kw = {"target_height_mm": h_um / 1000.0}
        out = _result([], original={"fail_layers": 0, "warn_layers": 0})
        out.shape = FS.probe_shape(out, mush_ref, mushroom, p300, kw)
        row = FS.probe_row(h_um, out)
        assert row["as_is"] and row["ok"] is ok, row
        assert row["text"].startswith("Prints as it is" if ok else "Shape lost")
    out = _result([], original={"fail_layers": 3})                      # it fails as it is: not "already prints"
    assert not FS.prints_as_is(out) and FS.probe_row(100.0, out)["ok"] is False


def test_the_probe_runs_the_optimizer_and_measures_a_model_that_prints_as_it_is(p300):
    """A real (short) probe on a SYNTHETIC block that prints as it is: the optimizer returns no redesign — a pass now
    (the trash bin's reverse bug), with the model's fine cut sent back for the next heights."""
    block = trimesh.creation.box(extents=(1.0, 0.8, 0.5))
    out = FS.optimize(FS.ProbeSource(block), p300, intent="solid", target_height_mm=0.1, probe=True,
                      chain_budget_s=60.0)
    assert len(out) == 0 and FS.prints_as_is(out)
    assert out.shape is not None and out.shape["as_is"] and out.shape["kept"] > 0.95
    assert isinstance(out.shape_ref, FS.ShapeRef) and len(out.shape_ref.rows) == FS.SHAPE_REF_ROWS
    row = FS.probe_row(100.0, out)
    assert row["ok"] is True and row["text"].startswith("Prints as it is") and "shape_ref" in row
    again = FS.optimize(FS.ProbeSource(block, out.shape_ref), p300, intent="solid", target_height_mm=0.1, probe=True,
                        chain_budget_s=60.0)
    assert again.shape_ref is None and again.shape["kept"] == pytest.approx(out.shape["kept"])


def test_the_heights_around_the_one_asked():
    """Mike's own 50 / 250 / 500 / 750 / 1000 for 500 µm; in a box evenly from 10 % of its Z up to Z; a max width caps
    the heights above it."""
    assert FS.size_heights([20.0, 20.0, 14.0], {"mode": "height", "height_um": 500.0}, 2.0) == \
        (500.0, [50.0, 250.0, 500.0, 750.0, 1000.0])
    box = {"mode": "box", "box_um": [4000.0, 4000.0, 150.0], "separate": True}
    assert FS.size_heights([729.4, 746.8, 4.0], box, 2.0) == (150.0, [16.0, 50.0, 84.0, 116.0, 150.0])
    asked, hs = FS.size_heights([60.0, 31.0, 48.0], {"mode": "height", "height_um": 470.0}, 2.0)
    assert asked == 470.0 and hs == [48.0, 236.0, 470.0, 704.0, 940.0]
    # a 20 mm wide model at 500 µm tall is 714 µm wide; a 1,000 µm max width stops the heights at 700 µm
    asked, hs = FS.size_heights([20.0, 20.0, 14.0], {"mode": "height", "height_um": 500.0, "max_width_um": 1000.0}, 2.0)
    assert asked == 500.0 and max(hs) == 700.0 and hs[:3] == [50.0, 250.0, 500.0]
    asked, hs = FS.size_heights([20.0, 20.0, 10.0], {"mode": "scale", "scale": 0.05}, 2.0)
    assert asked == pytest.approx(500.0) and hs == [50.0, 250.0, 500.0, 750.0, 1000.0]


def _ok_row(h, ok):
    if ok:
        return {"height_um": h, "ok": True, "name": "D", "text": "Printable", "tip": "",
                "shape": {"kept": 0.9}}
    return {"height_um": h, "ok": False, "fail_layers": 3, "features": [], "text": "3 layers fail", "tip": "",
            "timed_out": False}


def test_nearest_first_then_an_early_stop_then_at_most_two_halving_steps():
    s = FS.SizeSearch(500.0, heights=[50.0, 250.0, 500.0, 750.0, 1000.0], layer_um=2.0)
    tried = []

    def probe(h):
        tried.append(h)
        return _ok_row(h, h >= 600.0)                                  # prints from 600 µm up
    FS.run_find_size(probe, s)
    # 500 fails; 250 (the lower of the two at 250 µm away) fails; 750 prints — 50 and 1000 cannot beat it;
    # then halving toward 500 on whole 2 µm layers: 624 prints, 562 fails
    assert tried == [500.0, 250.0, 750.0, 624.0, 562.0]
    assert s.bisected == 2 and s.pick()["height_um"] == 624.0
    s = FS.SizeSearch(500.0, heights=[50.0, 250.0, 500.0, 750.0, 1000.0], layer_um=2.0)
    FS.run_find_size(lambda h: _ok_row(h, True), s)
    assert [r["height_um"] for r in s.rows] == [500.0] and s.pick()["height_um"] == 500.0   # nothing can beat it


def test_a_try_at_the_time_cap_is_not_settled_and_never_a_pass():
    row = FS.unsettled_row(500.0, 300.0)
    assert row["ok"] is False and row["unsettled"] and row["text"] == "Not settled in 5 min"
    s = FS.SizeSearch(500.0, heights=[50.0, 250.0, 500.0, 750.0, 1000.0], layer_um=2.0)
    s.add(row)
    s.add(_ok_row(250.0, True))
    assert s.pick()["height_um"] == 250.0 and s.boundary() is None     # an unsettled try is no boundary
    assert s._bisect_height() is None                                  # … and nothing to halve toward
    s2 = FS.SizeSearch(500.0, heights=[250.0, 500.0], layer_um=2.0)
    s2.add(FS.unsettled_row(500.0))
    s2.add(FS.unsettled_row(250.0))
    l1, _ = s2.warning_lines()
    assert l1.startswith("Cause of failure: likely the time limit")


def test_shape_lost_everywhere_says_so():
    s = FS.SizeSearch(500.0, heights=[250.0, 500.0], layer_um=2.0)
    for h in (250.0, 500.0):
        s.add({"height_um": h, "ok": False, "shape_lost": True, "features": [], "text": "Shape lost", "tip": ""})
    l1, l2 = s.warning_lines()
    assert "loses the model's shape" in l1 and len(l1) <= 100 and len(l2) <= 100


def test_the_sheet_caps_a_try_and_moves_on(sheet, monkeypatch):
    """A try past the wall-time cap ends as "Not settled …" and the search goes on to the next height."""
    install_fake(monkeypatch, lambda h: h < 100.0, delay=3.0)
    monkeypatch.setattr(type(sheet), "_try_cap_s", lambda self: 0.6)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and len(sh._find["search"].rows) >= 2, 30)
    sh.stop_find_size()
    assert wait(lambda: not sh.running(), 10)
    rows = sh._find["search"].rows
    first = next(r for r in rows if r["height_um"] == 150.0)
    assert first.get("unsettled") and first["ok"] is False and first["text"].startswith("Not settled")


def test_the_sheet_passes_the_models_cut_to_every_later_height(sheet, monkeypatch):
    import functools
    seen = []
    real = FS.optimize

    @functools.wraps(real)                     # (the worker passes only the keywords optimize() names)
    def spy(source, profile, **kw):
        seen.append(getattr(source, "shape_ref", None))
        return real(source, profile, **kw)
    calls = install_fake(monkeypatch, lambda h: h >= 200.0)
    monkeypatch.setattr(FS, "optimize", spy)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sheet.start_find_size()
    assert wait(lambda: sheet._find is not None and not sheet._find["active"], 60)
    assert len(seen) == len(calls) >= 3 and seen[0] is None and all(isinstance(r, FS.ShapeRef) for r in seen[1:])
    pick = sheet._find["search"].pick()
    assert pick is not None and "Shape kept:" in pick["text"]
    assert "shape kept" in sheet.find_pick._text.text()


# --------------------------------------------------------------------------- #
# S2 — a clean start per model
# --------------------------------------------------------------------------- #
def _other_model(sh):
    """Model B: another SYNTHETIC part with its own slice."""
    from ajslice.gui.stl_panel import memory_model
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.ui import _helpers as H
    mesh = trimesh.creation.cylinder(radius=10.0, height=0.2)
    p = sh.profile()[1]
    res = slice_mesh_obj(mesh.copy(), p, target_height_mm=0.05)
    st = H.layer_status_for(res)
    ps = types.SimpleNamespace(plan=res.plan, statuses=st["statuses"], key=("syn", "coaster"), result=res, mesh=None)
    return ps, memory_model(mesh.copy(), "coaster")


def test_a_new_model_clears_the_search_and_every_widget_it_filled(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: False)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and not sh._find["active"], 60)
    assert sh.find_table.rowCount() > 0 and sh.closest_pane is not None and sh.pages.currentIndex() == 1
    a_mesh = sh._find["source"]
    ps, model = _other_model(sh)
    sh.set_source(ps, model=model, nozzle="300",
                  size={"mode": "box", "sha": model.sha, "box_um": [4000.0, 4000.0, 50.0], "separate": True})
    pump(0.05)
    assert sh._find is None and sh.pages.currentIndex() == 0
    assert sh.find_table.rowCount() == 0 and not sh.find_panel.isVisibleTo(sh)
    assert not sh.find_use.isVisibleTo(sh) and not sh.find_show.isVisibleTo(sh) and sh.find_note.text() == ""
    assert sh.closest_pane is None and not sh.cmp_warn.isVisibleTo(sh) and not sh.panes
    assert all(v.get("source") is not a_mesh for v in sh._find_memo.values())   # A's mesh is let go
    started = []
    sh.start = lambda **kw: started.append(1)
    sh.use_found_size()
    assert not started                                                 # never B at A's pick


def test_use_this_size_never_runs_another_models_pick(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: h >= 100.0)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and not sh._find["active"], 60)
    assert sh._find["search"].pick() is not None
    sh.model = _other_model(sh)[1]                                      # (as if the model changed under the sheet)
    started = []
    sh.start = lambda **kw: started.append(1)
    sh.use_found_size()
    assert not started and sh._find is None


def test_opening_a_file_mid_search_stops_the_search(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: False, delay=20.0)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    changed = []
    sh.runChanged.connect(changed.append)
    sh.start_find_size()
    assert wait(lambda: sh.job is not None and sh.job.running, 10)
    ps, model = _other_model(sh)
    t0 = time.monotonic()
    sh.set_source(ps, model=model, nozzle="300", size={"mode": "height", "sha": model.sha, "height_um": 50.0})
    assert sh._find is None and not sh.running() and changed[-1] is False
    assert time.monotonic() - t0 < 2.0 and sh.model is model           # the sheet now holds B
    # the window opened a file while the sheet was closed: its poll sees the window's model change
    open_with(sh, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh.start_find_size()
    assert wait(lambda: sh.job is not None and sh.job.running, 10)
    sh.window().model = model
    assert wait(lambda: sh._find is None and not sh.running(), 5)
    del sh.window().model


def test_a_preset_change_clears_the_search(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: h >= 100.0)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and not sh._find["active"], 60)
    lfp = ProcessProfile.from_nozzle("300-LFP")
    sh._active = lambda: ("300-LFP", lfp)
    sh.refresh_profile()
    assert sh._find is None and not sh.find_panel.isVisibleTo(sh)


def test_a_finished_search_shows_again_when_its_model_is_reopened(sheet, monkeypatch):
    install_fake(monkeypatch, lambda h: h >= 100.0)
    req = {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0}
    open_with(sheet, req)
    sh = sheet
    sh.start_find_size()
    assert wait(lambda: sh._find is not None and not sh._find["active"], 60)
    rows = [r["height_um"] for r in sh._find["search"].rows]
    pick = sh._find["search"].pick()["height_um"]
    ps, model = _other_model(sh)
    sh.set_source(ps, model=model, nozzle="300", size={"mode": "height", "sha": model.sha, "height_um": 50.0})
    assert sh._find is None
    open_with(sh, req)                                                 # model A again, the same envelope
    assert sh._find is not None and [r["height_um"] for r in sh._find["search"].rows] == rows
    assert sh.find_use.isVisibleTo(sh) and sh.find_note.text().endswith("earlier this session")
    started = []
    sh.start = lambda **kw: started.append(sh.height.value())
    sh.use_found_size()
    assert started == [pytest.approx(pick)]


# --------------------------------------------------------------------------- #
# S3 — sizes for any model
# --------------------------------------------------------------------------- #
def grill_mesh(bar=0.02, slot=0.01, n=20, frame=0.05, h=0.1, length=0.6):
    """A SYNTHETIC grill (as loaded, mm): `n` bars `bar` wide, `slot` apart, in a `frame` — its printable scale by
    hand: bars need line / bar, slots clearance / slot."""
    w = n * bar + (n - 1) * slot
    outer = shapely.box(0, 0, w + 2 * frame, length + 2 * frame)
    holes = [shapely.box(frame + i * (bar + slot) + bar, frame, frame + i * (bar + slot) + bar + slot, frame + length)
             for i in range(n - 1)]
    return trimesh.creation.extrude_polygon(outer.difference(shapely.union_all(holes)), h)


@pytest.mark.parametrize("slot, limit, by_hand", [(0.01, "gaps", 60.0 / 10.0), (0.03, "bars", 55.0 / 20.0)])
def test_the_footprint_search_on_a_grid_of_bars_and_gaps(p300, slot, limit, by_hand):
    """Preset 300: one line 55 µm, clearance 60 µm. Bars 20 µm need ×2.75; slots 10 µm need ×6, 30 µm ×2 — the answer is
    the larger, with the search's 0.5 % margin."""
    from ajslice.slicer.scale import SCALE_MARGIN, min_printable_scale
    rep = min_printable_scale(grill_mesh(slot=slot), p300, as_designed=True)
    assert rep.scale == pytest.approx(by_hand * (1 + SCALE_MARGIN), rel=0.01) and rep.limit == limit
    assert rep.bar_scale == pytest.approx(2.75 * (1 + SCALE_MARGIN), rel=0.01)
    assert rep.gap_scale == pytest.approx(0.06 / slot * (1 + SCALE_MARGIN), rel=0.01)
    assert rep.line_um == 55.0 and rep.clearance_um == 60.0 and len(rep.bodies) == 1
    old = min_printable_scale(grill_mesh(slot=slot), p300)              # the min-trace test alone: unchanged
    assert old.scale < rep.scale and not hasattr(old, "bar_scale")


def test_the_line_width_and_clearance_at_that_layer_count():
    """300-LFP spreads with the stack: 10 layers (the height fixed, scaled separately) → one line 104 µm, clearance
    75 µm — bars 20 µm need ×5.2, slots 10 µm ×7.5."""
    from ajslice.slicer.scale import SCALE_MARGIN, min_printable_scale
    lfp = ProcessProfile.from_nozzle("300-LFP")
    rep = min_printable_scale(grill_mesh(), lfp, as_designed=True, z_extent_mm=0.02)
    assert rep.n_layers == 10 and rep.line_um == pytest.approx(104.0) and rep.clearance_um == pytest.approx(75.0)
    assert rep.bar_scale == pytest.approx(5.2 * (1 + SCALE_MARGIN), rel=0.01)
    assert rep.scale == pytest.approx(7.5 * (1 + SCALE_MARGIN), rel=0.01)


def test_every_part_counts_on_its_own(p300):
    """Two parts side by side: a coarse grill and a fine one — the whole set takes the fine one's size, part by part
    (its slots are a small share of the pair's area)."""
    from ajslice.slicer.scale import min_printable_scale
    fine = grill_mesh(slot=0.01, n=6)
    coarse = grill_mesh(slot=0.04, n=30)
    coarse.apply_translation((fine.extents[0] + 0.5, 0.0, 0.0))
    rep = min_printable_scale(trimesh.util.concatenate([fine, coarse]), p300, as_designed=True)
    assert len(rep.bodies) == 2
    assert rep.scale == pytest.approx(max(b["scale"] for b in rep.bodies)) and rep.scale > 5.9


def test_a_sizes_envelope(mushroom):
    """X and Y × the factor; the height with them, unless the run scales it separately (then it keeps its own)."""
    ex = [20.0, 20.0, 14.0]
    base = {"intent": "preserve", "target_height_mm": 0.14, "max_width_mm": None, "preset": "300"}
    assert FS.run_factors(ex, base, 2.0) == pytest.approx((0.01, 0.01))
    p = FS.size_prm(base, ex, 0.03, 2.0)
    assert p["target_height_mm"] == pytest.approx(0.42) and p.get("box_mm") is None and p["intent"] == "preserve"
    box = {"intent": "solid", "box_mm": (4.0, 4.0, 0.15), "separate_z": True, "target_height_mm": 0.15}
    f0, fz = FS.run_factors(ex, box, 2.0)
    assert f0 == pytest.approx(0.2) and fz == pytest.approx(0.15 / 14.0)
    p = FS.size_prm(box, ex, 0.4, 2.0)
    assert p["box_mm"] == pytest.approx((8.0, 8.0, 0.15)) and p["separate_z"] is True
    a, b = FS.mid_factors(1.0, 8.0)
    assert (a, b) == pytest.approx((2.0, 4.0))                          # an even (geometric) spread


def test_the_check_slice_confirms_the_design_optimized_size(p300):
    """A short grill at its as-designed size prints as designed (a real slice); at half that size it does not."""
    from ajslice.slicer.scale import min_printable_scale
    g = grill_mesh(h=0.008)
    s = min_printable_scale(g, p300, as_designed=True).scale
    ok = FS.designed_check(g, p300, {"intent": "preserve", "target_height_mm": 0.008 * s}, name="grill")
    assert ok["fail_layers"] == 0 and ok["as_designed"], ok["losses"]
    c = ok["candidate"]
    assert c is not None and c.result is not None and c.mesh is not None and c.metrics.volume_iou == pytest.approx(1.0)
    assert FS.check_line(ok, "×6.03") == "At ×6.03 the whole design prints as designed (checked by a real slice)"
    half = FS.designed_check(g, p300, {"intent": "preserve", "target_height_mm": 0.008 * s / 2.0}, name="grill")
    assert not half["as_designed"] and half["losses"]
    assert len(FS.check_line(half, "×3")) <= 100


def test_a_design_keeping_under_half_its_openings_is_not_called_preserve():
    from ajslice.optimize.candidates import intent_label, openings_kept
    from ajslice.optimize.contracts import Metrics

    def cand(intent, holes):
        m = Metrics(volume_iou=0.9, silhouette_iou={}, mean_dist_um=0, max_dist_um=0, volume_ratio=1, added_mm3=0,
                    removed_mm3=0, elements={"holes_top": holes, "bodies": (1, 1)})
        return Candidate(name="x", intent=intent, ops=[], stack=None, metrics=m)
    lab, tip = intent_label(cand("preserve", (21, 3)))
    assert lab == "Simplified design" and "3 of the original's 21 openings" in tip
    assert openings_kept(cand("preserve", (21, 3))) == (3, 21)
    assert intent_label(cand("preserve", (21, 11)))[0] == "Preserve design"
    assert intent_label(cand("preserve", (0, 0)))[0] == "Preserve design"
    assert intent_label(cand("solid", (21, 1)))[0] == "Solid / max infill"


# --------------------------------------------------------------------------- #
# S3 — the size row in the sheet (a fake optimizer; the footprint search and the check slice are real)
# --------------------------------------------------------------------------- #
GRILL = grill_mesh(h=0.008, n=12)


@pytest.fixture
def grill_sheet(qapp, p300):
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.optimizer import OptimizerSheet
    from ajslice.gui.stl_panel import memory_model
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.ui import _helpers as H
    host = QWidget()
    host.resize(1600, 1000)
    sh = OptimizerSheet(host, active_profile=lambda: ("300", p300))
    res = slice_mesh_obj(GRILL.copy(), p300, target_height_mm=0.008)
    stat = H.layer_status_for(res)
    ps = types.SimpleNamespace(plan=res.plan, statuses=stat["statuses"], key=("syn", "grill"), result=res, mesh=None)
    model = memory_model(GRILL.copy(), "grill")
    sh.set_source(ps, model=model, nozzle="300", size={"mode": "height", "sha": model.sha, "height_um": 8.0})
    sh.open_sheet()
    yield sh
    if sh.job is not None and sh.job.running:
        sh.job.cancel()
        wait(lambda: not sh.running(), 10)
    sh.deleteLater()
    host.deleteLater()


def install_designs(monkeypatch):
    """candidates.optimize → one printable stand-in design: the model itself at the size asked of it."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize.stack import stack_from_mesh
    from ajslice.optimize.contracts import Metrics
    calls = []

    def fake(source, profile, *, box_mm=None, separate_z=False, **kw):
        sk = {"box_mm": box_mm, "separate_z": separate_z} if box_mm is not None else \
            {"target_height_mm": kw.get("target_height_mm"), "max_width_mm": kw.get("max_width_mm")}
        calls.append(sk)
        st = stack_from_mesh(source, profile, **sk)
        m = Metrics(volume_iou=0.9, silhouette_iou={"top": 1.0, "front": 1.0, "side": 1.0}, mean_dist_um=1.0,
                    max_dist_um=2.0, volume_ratio=1.0, added_mm3=0.0, removed_mm3=0.0,
                    elements={"holes_top": (11, 11)}, fail_layers=0)
        c = Candidate(name="Solid support", intent=kw.get("intent", "preserve"), ops=[], stack=st, metrics=m)
        h = st.n_layers * st.layer_height_mm
        c.mesh = trimesh.creation.box(extents=(st.meta["extents_mm"][0], st.meta["extents_mm"][1], h))
        return C.Candidates([c])
    monkeypatch.setattr(C, "optimize", fake)
    return calls


def test_any_model_gets_the_four_sizes(grill_sheet, monkeypatch):
    calls = install_designs(monkeypatch)
    sh = grill_sheet
    sh.start()
    assert wait(lambda: sh.job is None and sh.pages.currentIndex() == 1, 60)
    pump(0.1)
    sz = sh._sizes
    assert sz is not None and sh.size_row.isVisibleTo(sh) and not sz["searching"]
    assert [sh.size_pick.button(k).text() for k in ("true", "design")] == ["True to scale", "Design-optimized"]
    f0, fd = sz["f"]["true"], sz["f"]["design"]
    assert fd / f0 == pytest.approx(6.0 * 1.005, rel=0.02)            # the grill's slots: 10 µm → 60 µm
    m1, m2 = sz["f"]["mid1"], sz["f"]["mid2"]
    assert m1 / f0 == pytest.approx((fd / f0) ** (1 / 3), rel=1e-6) and m2 / f0 == pytest.approx((fd / f0) ** (2 / 3))
    assert sh.size_pick.button("mid1").text() == f"×{m1 / f0:.3g}" and sh.size_pick.button("mid1").isEnabled()
    assert sh.size_line.text().endswith("the size asked") and len(calls) == 1
    # a size between: nothing is run until asked; set it by its footprint
    sh.size_pick._pick("mid1")
    assert len(calls) == 1 and sh.size_make.isVisibleTo(sh) and sh.size_edit.isVisibleTo(sh) and not sh.candidates
    w_mm = max(sz["extents"][:2])
    sh.size_fp.setValue(round(w_mm * f0 * 2.0 * 1000.0))                  # twice the size asked
    sh._size_edited("fp")
    assert sh.size_scale.value() == pytest.approx(2.0, abs=0.01) and sh.size_pick.button("mid1").text() == "×2"
    sh.size_make.click()
    assert wait(lambda: sh.job is None and sh._sizes["results"].get("mid1") is not None, 60)
    assert calls[-1]["target_height_mm"] == pytest.approx(GRILL.extents[2] * f0 * 2.0, rel=0.01)
    assert sh.candidates and sh.size_pick.current() == "mid1"
    # Design-optimized: the check slice (real) — the grill prints as designed there, offered with Use
    sh.size_pick._pick("design")
    pump(0.1)
    res = sh._sizes["results"]["design"]
    assert res["check"]["fail_layers"] == 0 and len(calls) == 2         # a check slice, not an optimizer run
    assert sh.candidates and sh.candidates[0].name == "As designed" and sh.use_btns
    assert sh.size_msg.isVisibleTo(sh) and "as designed" in sh.size_msg._text.text()
    # True to scale: the first run's designs again, nothing re-run
    sh.size_pick._pick("true")
    assert sh.candidates and sh.candidates[0].name == "Solid support" and len(calls) == 2


def test_a_model_that_already_prints_as_designed_has_no_sizes_between(sheet, monkeypatch):
    """The flat part prints as designed at the size asked: Design-optimized is that size, nothing between."""
    install_designs(monkeypatch)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start()
    assert wait(lambda: sh.job is None and sh._sizes is not None and not sh._sizes["searching"], 60)
    assert sh._sizes["search"]["same"] and sh._sizes["f"]["design"] == sh._sizes["f"]["true"]
    assert not sh.size_pick.button("mid1").isEnabled() and sh.size_pick.button("design").isEnabled()


def test_the_sizes_start_clean_on_another_model(grill_sheet, monkeypatch):
    install_designs(monkeypatch)
    sh = grill_sheet
    sh.start()
    assert wait(lambda: sh.job is None and sh._sizes is not None, 60)
    ps, model = _other_model(sh)
    sh.set_source(ps, model=model, nozzle="300", size={"mode": "height", "sha": model.sha, "height_um": 50.0})
    assert sh._sizes is None and not sh.size_row.isVisibleTo(sh)
