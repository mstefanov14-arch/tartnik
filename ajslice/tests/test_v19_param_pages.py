"""
The parametric pages in 1.9 (rows B6, B7, B8), offscreen, at preset 300 and at preset 300-LFP:

* B6 — a base pad is offered (off until chosen) on the wavy wall, pillar grid and simple lattice pages; when chosen the
  plan gains the pad's layers and the design is lifted by them; off, the page's output is what it was;
* B7 — after Generate the action bar offers Export… with Regenerate beside it; any change of an input marks the result
  stale (Regenerate and an "inputs changed" line) and Export never writes it; the new fields are kept by projects and
  undo like their neighbours;
* B8 — every slider of the simple lattice builder spans what the lattice can build (no position is snapped back or
  refused), and the angle slider re-solves the design and redraws the preview as it moves, without Apply, on a worker
  thread that the window's close cancels.

Synthetic inputs only; every number is the software's own.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import threading

import pytest

pytest.importorskip("PySide6")

from ajslice import lattice as L  # noqa: E402
from ajslice.gui import lattice_builder as B  # noqa: E402
from ajslice.gui import lattice_page as LP  # noqa: E402
from ajslice.gui import param_panel as PP  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401  (fixtures)

SHARED_WINDOW = True
PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param("300", id="300")]
CLI_WORDS = ("--", "ajslice", "CLI", "base_pad", "pad_layers")


def _prof(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle("300-LFP")


WAVY = dict(d=1.0, ys=175.0, xs=100.0, name="WavyWall_1mm_x3", trim=True, layers=3)
GRID = dict(layers=20, gap=500.0, rows=2, angles="90, 70", name="CriticalAngle_Sweep")


def _design_ks(plan) -> set:
    ks = {pf.k for pf in plan.paths if not str(pf.id).startswith("PAD_")}
    ks |= {k for c in plan.columns for (k, _x, _y) in c.centers}
    return ks


# --------------------------------------------------------------------------- #
# B6: the base pad (generators, Qt-free)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_base_pad_lifts_the_wavy_wall_and_the_grid(preset):
    prof = _prof(preset)
    for kind, prm in (("wavy", WAVY), ("grid", GRID)):
        off = PP.generate(kind, dict(prm), prof, 3, None)
        on = PP.generate(kind, dict(prm, base_pad=True, pad_layers=3), prof, 3, None)
        p0, p1 = off["plan"], on["plan"]
        pad_ks = {pf.k for pf in p1.paths if str(pf.id).startswith("PAD_")}
        assert pad_ks == {0, 1, 2}, kind                                   # the pad's layers at the bottom
        assert min(_design_ks(p1)) == 3                                    # the design starts on top of them
        assert p1.n_layers == max(_design_ks(p1)) + 1 > p0.n_layers
        assert any("base pad" in ln for ln in p1.extra_header)
        assert on["key"][-1] == ("base pad", 3) and off["key"] != on["key"]
        # off: the plan is the one the page made before (the same generator call, no pad)
        again = PP.generate(kind, dict(prm, base_pad=False, pad_layers=7), prof, 3, None)
        assert H.plan_to_json(again["plan"]) == H.plan_to_json(p0) and again["key"] == off["key"]


@pytest.mark.parametrize("preset", PRESETS)
def test_base_pad_in_the_lattice_builder_reaches_the_generator(preset):
    prof = _prof(preset)
    d, _ = B.solve(B.Design(nx=1, ny=1), prof, "")
    v0 = B.to_values(d, prof)
    assert v0["base_pad"] is False and v0["pad_layers"] == 4                # off until chosen, the card's default
    d2, notes = B.solve(B.replace(d, base_pad=True, pad_layers=3), prof, "pad")
    assert not notes
    v = B.to_values(d2, prof)
    assert v["base_pad"] is True and v["pad_layers"] == 3
    vals = dict(LP.family_defaults("pillar_strut"), **v)
    assert LP.problem("pillar_strut", prof, vals) is None
    plan = L.lattice("pillar_strut", prof, **LP.lattice_kwargs("pillar_strut", vals))
    n = B.numbers(d2, prof)
    assert plan.n_layers == n["layers"] + 3 and plan.lattice_info["pad"]["layers"] == 3
    assert min(k for c in plan.columns for (k, _x, _y) in c.centers) == 3
    geo = B.preview(d2, prof)                                              # the preview lifts the lattice too
    assert geo["pad_um"] == 3 * float(prof.layer_height_um)
    assert min(p[2] for p in geo["pillars"]) == pytest.approx(geo["pad_um"])


# --------------------------------------------------------------------------- #
# B8: every slider position builds (Qt-free)
# --------------------------------------------------------------------------- #
def _card_ok(kind: str, prof, d) -> None:
    """The card's values for `d` are inside the card's ranges and nothing in them is refused."""
    v = dict(LP.family_defaults(kind), **B.to_values(d, prof))
    for p in L.lattice_params(kind):
        x = v.get(p["name"])
        if x is None or p["type"] not in ("int", "float"):
            continue
        assert p["min"] is None or x >= p["min"] - 1e-9, (p["name"], x)
        assert p["max"] is None or x <= p["max"] + 1e-9, (p["name"], x)
    assert LP.problem(kind, prof, v) is None, (kind, v)


DESIGNS = [pytest.param(dict(kind="pillar_strut", cell="node", shape="hex", nx=3, ny=3), id="ps-auto"),
           pytest.param(dict(kind="pillar_strut", cell="x", shape="square", height_um=400.0, nx=2, ny=2),
                        id="ps-x-held"),
           pytest.param(dict(kind="truss", cell="octet", shape="square", nx=2, ny=2), id="truss-octet"),
           pytest.param(dict(kind="cellular", cell="triangle", shape="triangle", height_um=40.0, nx=3, ny=3),
                        id="walls")]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("spec", DESIGNS)
def test_no_slider_position_is_snapped_or_refused(preset, spec):
    prof = _prof(preset)
    d, _ = B.solve(B.Design(**spec), prof, "")
    rng = B.slider_ranges(d, prof)
    dz = float(prof.layer_height_um)
    moves = {"pitch": lambda d, x: B.replace(d, pitch_um=float(x), nz=None if d.height_um is not None else d.nz),
             "height": lambda d, x: B.replace(d, height_um=float(x), nz=None),
             "cells": lambda d, x: B.replace(d, size="cells", nx=int(x), ny=int(x)),
             "width": lambda d, x: B.replace(d, size="width", width_um=float(x))}
    for what, (lo, hi) in rng.items():
        assert lo <= hi, (what, lo, hi)
        if what == "angle":
            continue
        step = {"pitch": 1.0, "height": dz, "cells": 1.0, "width": 10.0}[what]
        for x in sorted({lo, hi, round((lo + hi) / 2.0 / step) * step}):
            moved, notes = B.solve(moves[what](d, x), prof, what)
            assert not notes, (what, x, notes)                             # nothing snapped back, nothing said
            got = {"pitch": moved.pitch_um, "height": moved.height_um, "cells": moved.nx,
                   "width": moved.width_um}[what]
            assert got == pytest.approx(x), (what, x, got)
            _card_ok(d.kind, prof, moved)
        if what in ("pitch", "height") and d.kind != "cellular":
            past, notes = B.solve(moves[what](d, hi + step), prof, what)   # one step past the end does snap
            assert notes or past.pitch_um != hi + step
    if "angle" in rng:                                                    # the angle: every position builds
        lo, hi = rng["angle"]
        for a in (None, round((lo + hi) / 2.0, 1), hi):
            res = B.angle_step(d, prof, a)
            assert (res["design"].angle or B.angle_min_deg(prof)) == pytest.approx(a or B.angle_min_deg(prof))
            _card_ok(d.kind, prof, res["design"])


def test_a_steep_angle_on_a_held_height_lowers_the_pitch_and_builds():
    prof = _prof("300")
    d, _ = B.solve(B.Design(nx=1, ny=1, height_um=400.0), prof, "")
    top = B.angle_max_deg(d, prof)
    assert 40.0 < top < B.ANGLE_MAX_DEG
    res = B.angle_step(d, prof, top)
    d2 = res["design"]
    assert d2.height_um == 400.0 and d2.angle == pytest.approx(top) and d2.pitch_um < d.pitch_um
    assert res["notes"][0].startswith("Pitch lowered to") and len(res["notes"][0]) <= 100
    plan = L.lattice("pillar_strut", prof, **LP.lattice_kwargs("pillar_strut", dict(LP.family_defaults(
        "pillar_strut"), **B.to_values(d2, prof))))
    assert min(plan.lattice_info["strut_angle_built_deg"]) >= top - 1e-6
    above = B.replace(d, angle=top + B.ANGLE_STEP_DEG)                    # one tenth steeper: no pitch makes room
    assert not B._fits(B.replace(above, pitch_um=float(B.pitch_lo_um(d, prof))), prof)


# --------------------------------------------------------------------------- #
# B8: the angle slider on the page (offscreen)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _page(app, preset="300"):
    page = LP.LatticePage()
    page.resize(420, 1600)
    page.show()
    page.set_profile(_prof(preset))
    app.processEvents()
    return page


def _drop(page) -> None:
    """The page goes now: its estimate timer stopped, its work cancelled, the widget deleted (no count of it runs on
    into the next test)."""
    from PySide6.QtCore import QCoreApplication, QEvent
    page._timer.stop()
    page.stop_estimate()
    page.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("preset", PRESETS)
def test_dragging_the_angle_redraws_the_preview_without_apply(app, preset):
    page = _page(app, preset)
    b = page.builder
    sl = b.angle_row.slider
    assert b.angle_row.isVisibleTo(page) and sl.minimum() < sl.maximum()
    h0, card0 = b.preview.geo["height_um"], page.values()
    threads = []
    real = B.angle_step

    def spy(*a, **kw):
        threads.append(threading.current_thread() is threading.main_thread())
        return real(*a, **kw)
    B.angle_step = spy
    try:
        sl.setSliderDown(True)                                             # the user holds the handle
        sl.setValue(sl.minimum() + (sl.maximum() - sl.minimum()) // 3)
        assert b._angle_timer.isActive() or b._angle_job is not None      # worked out later, off the GUI thread
        b.settle()
        assert threads and not any(threads)
        mid = b.preview.geo["height_um"]
        assert mid > h0 and b.design.angle == pytest.approx(sl.value() * B.ANGLE_STEP_DEG)
        assert page.values() == card0                                     # held: the card waits for the release
        sl.setValue(sl.maximum())
        b.settle()
        assert b.preview.geo["height_um"] > mid                           # it follows as the handle moves
        sl.setSliderDown(False)
        b._angle_released()
        page._timer.stop()                         # (the card's own count of a 20 mm lattice is not this test's)
        app.processEvents()
    finally:
        B.angle_step = real
    v = page.values()
    assert v["strut_angle_deg"] == pytest.approx(sl.maximum() * B.ANGLE_STEP_DEG)
    assert page.invalid_reason() is None and LP.problem(page.kind(), page._prof, v) is None   # the top builds
    sl.setValue(sl.minimum())                                              # back to the preset's own angle
    b.settle()
    assert page.values()["strut_angle_deg"] is None
    _drop(page)


def test_closing_cancels_the_angle_worker(app):
    page = _page(app)
    b = page.builder
    started = threading.Event()
    real = B.angle_step

    def slow(*a, cancel_token=None, **kw):                                  # a long step that checks its token
        started.set()
        for _ in range(500):
            if cancel_token is not None and cancel_token.cancelled:
                break
            threading.Event().wait(0.01)
        if cancel_token is not None:
            cancel_token.check()
        return real(*a, cancel_token=cancel_token, **kw)
    B.angle_step = slow
    try:
        b.angle_row.slider.setValue(b.angle_row.slider.maximum())
        b._angle_timer.stop()
        b._angle_start()
        job = b._angle_job
        assert job is not None and started.wait(5.0) and job.running
        page.stop_estimate()                                               # what the window's close calls
        assert not job._thread.is_alive() and job.cancelled
    finally:
        B.angle_step = real
    _drop(page)


def test_the_builder_offers_the_base_pad(app):
    page = _page(app)
    b = page.builder
    assert b.pad.isVisibleTo(page) and not b.pad.isChecked() and not b.pad_row.isVisibleTo(page)
    b.pad.setChecked(True)
    app.processEvents()
    assert b.pad_row.isVisibleTo(page) and page.values()["base_pad"] is True and page.values()["pad_layers"] == 4
    assert page.form().fields["base_pad"].isChecked()                      # the card's own switch follows
    assert LP.body_layers(page.kind(), page._prof, page.values()) == B.numbers(b.design, page._prof)["layers"] + 4
    for w in (b.pad,):
        assert not any(c in w.text() + w.toolTip() for c in CLI_WORDS)
    page.form().set_value("base_pad", False)                              # Advanced drives the builder back
    app.processEvents()
    assert not b.pad.isChecked() and not b.pad_row.isVisibleTo(page)
    _drop(page)


# --------------------------------------------------------------------------- #
# B6 / B7 in the window
# --------------------------------------------------------------------------- #
def _gen(win, kind: str) -> None:
    win.set_source("param")
    if win.struct_card.current_kind() != kind:
        win.struct_card.kind.set_current(kind, emit=True)
    pump(0.02)
    win.generate()
    settle(win)


def _bar(win):
    return win.inspector.action


def test_the_wavy_and_grid_pages_offer_the_base_pad(win):
    card = win.struct_card
    win.set_source("param")
    for kind, (box, field, row) in card._base_pad_fields().items():
        card.kind.set_current(kind, emit=True)
        pump(0.02)
        assert box.isVisibleTo(card) and not box.isChecked() and not row.isVisibleTo(card)
        assert field.value() == 4 and "base_pad" not in card.params()
        assert not any(c in box.text() + box.toolTip() + row.label.text() for c in CLI_WORDS)
        box.setChecked(True)
        pump(0.02)
        assert row.isVisibleTo(card) and card.params()["base_pad"] is True and card.params()["pad_layers"] == 4
    card.kind.set_current("grid", emit=True)
    card.grid_layers.setValue(20)
    card.grid_layers.valueEdited.emit(20)
    _gen(win, "grid")
    plan = win.ps.plan
    assert {pf.k for pf in plan.paths if str(pf.id).startswith("PAD_")} == {0, 1, 2, 3}
    assert min(_design_ks(plan)) == 4 and plan.n_layers == 24
    for kind, (box, _f, _r) in card._base_pad_fields().items():
        box.setChecked(False)
    pump(0.02)


def test_a_change_marks_the_result_stale_and_export_waits(win):
    card = win.struct_card
    card.kind.set_current("wavy", emit=True)
    card.wavy_d.setValue(1.0)
    card.wavy_d.valueEdited.emit(1.0)
    _gen(win, "wavy")
    bar = _bar(win)
    assert win.param_fresh() and bar.primary.text() == "Export…" and bar.second.isVisibleTo(bar)
    assert bar.second.text() == "Regenerate" and not bar.note.isVisibleTo(bar)
    win.primary()                                                          # Ctrl+Enter: the export sheet opens
    pump(0.05)
    sheet = win._export_sheets.get("param")
    assert sheet is not None and sheet.isVisible()
    card.wavy_ys.setValue(200.0)                                           # an input changes: stale
    card.wavy_ys.valueEdited.emit(200.0)
    pump(0.05)
    assert win.param_stale() and not sheet.isVisible()                    # the older result's sheet closed
    assert bar.primary.text() == "Regenerate" and not bar.second.isVisibleTo(bar)
    assert bar.note.isVisibleTo(bar) and "Inputs changed" in bar.note.text()
    n_before = len(win.toasts.toasts())
    win.open_export()                                                      # Ctrl+E: refused, said
    pump(0.02)
    assert not sheet.isVisible() and len(win.toasts.toasts()) > n_before
    assert any("Regenerate first" in t.text.text() for t in win.toasts.toasts())
    win.primary()                                                          # Regenerate
    settle(win)
    assert win.param_fresh() and bar.primary.text() == "Export…" and win.ps.plan is win.param_result().plan
    # a setting the result is made from (the calibration square) marks it stale too; back again, fresh again
    tog = win.settings._toggles["cal_box"].box
    tog.setChecked(not tog.isChecked())
    pump(0.1)
    assert win.param_stale() and bar.primary.text() == "Regenerate"
    tog.setChecked(not tog.isChecked())
    pump(0.1)
    assert win.param_fresh() and bar.primary.text() == "Export…"
    win.regenerate()                                                       # Regenerate beside Export…
    settle(win)
    assert win.param_fresh()


def test_a_lattice_change_marks_the_result_stale(win):
    card = win.struct_card
    card.kind.set_current("lattice", emit=True)
    lat = card.lattice
    lat.builder.cells.slider.setValue(1)
    pump(0.05)
    _gen(win, "lattice")
    assert wait(lambda: win.param_result() is not None and not win.bg.busy("generate"), 120)
    assert win.param_fresh() and _bar(win).primary.text() == "Export…"
    lat.builder.pad.setChecked(True)                                       # the base pad is an input too
    pump(0.05)
    assert win.param_stale() and _bar(win).primary.text() == "Regenerate"
    lat.builder.pad.setChecked(False)
    pump(0.05)
    assert win.param_fresh()


def test_the_new_fields_are_kept_by_projects_and_undo(win):
    from ajslice.gui import undo as U
    card = win.struct_card
    card.kind.set_current("wavy", emit=True)
    card.wavy_basepad.setChecked(True)
    card.wavy_basepad_layers.setValue(6)
    state = U.card_state(card)
    assert state["fields"]["wavy_basepad"] is True and state["fields"]["wavy_basepad_layers"] == 6
    card.wavy_basepad.setChecked(False)
    card.wavy_basepad_layers.setValue(4)
    pump(0.02)
    U.apply_card_state(card, state)                                        # what a project and undo apply
    pump(0.02)
    assert card.wavy_basepad.isChecked() and card.wavy_basepad_layers.value() == 6
    assert card.wavy_basepad_row.isVisibleTo(card)                          # the row follows its switch
    assert U.key_label("card.fields.wavy_basepad", win) == "Base pad"
    card.lattice.builder.pad.setChecked(True)
    pump(0.02)
    assert U.lattice_state(card.lattice)["values"]["base_pad"] is True
    card.wavy_basepad.setChecked(False)
    card.lattice.builder.pad.setChecked(False)
    pump(0.02)
