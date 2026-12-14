"""
Tests of the desktop application shell, part 3 (v0.8 fix round): the blind QA findings of the shell
(docs/GUI_QA_REPORT.md #2 – #29, the shell's part).  Each test names its finding.  Offscreen; no OpenGL needed.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QRect, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from ajslice.ui import _helpers as H  # noqa: E402
from ajslice.ui import jobs as J  # noqa: E402

from .test_gui_app import (FIX, TILT30, VERTICAL, StubDialogs, load, pump, qapp, settle, slice_and_wait,  # noqa
                           type_into, wait, win)  # noqa: F401  (fixtures)

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True

FLAT = FIX / "SYNTH_flat_square_1mm.stl"


def toasts(win) -> list[str]:
    return [t.full_text for t in win.toasts.toasts()]


def generate(win, kind: str = "pad") -> None:
    win.set_source("param")
    win.struct_card.kind.set_current(kind, emit=True)
    pump(0.02)
    win.generate()
    settle(win)


# --------------------------------------------------------------------------- #
# #11 / #14 — the workspace wiring
# --------------------------------------------------------------------------- #
def test_a_temporary_prefs_builds_the_workspace_with_persist_false(qapp, tmp_path, monkeypatch):
    """--screenshot / a temporary Prefs → Workspace(persist=False); the user's Prefs → persist=True."""
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QWidget
    from ajslice.gui import window as W
    seen = []

    class Recording(QWidget):
        layerChanged = Signal(int)
        modeChanged = Signal(str)
        openRequested = Signal()
        fileDropped = Signal(str)
        parametricRequested = Signal()
        viewSaved = Signal(str)

        def __init__(self, parent=None, *, persist=True, theme="dark"):
            seen.append((persist, theme))
            super().__init__(parent)
            self.nav = QWidget(self)
            self._k = 0
            self._mode = "model"

        def show_empty(self, kind="stl"):
            pass

        def show_model(self, mesh, *, face_mask=None, scale=1.0, name=""):
            pass

        def show_plan(self, plan, statuses, *, ranges=(), mesh=None, explain=None, keep_layer=False):
            pass

        def clear_plan(self):
            pass

        def set_layer(self, k):
            self._k = int(k)

        def layer(self):
            return self._k

        def set_mode(self, mode):
            self._mode = mode

        def mode(self):
            return self._mode

        def set_busy(self, text):
            pass

        def set_theme(self, theme):
            pass

        def grab_png(self, mode=None, size=None):
            return b""
    monkeypatch.setattr(W, "workspace_class", lambda: Recording)
    prefs = W.Prefs(QSettings(str(tmp_path / "p.ini"), QSettings.Format.IniFormat))
    assert prefs.temporary and not W.Prefs(temporary=False).temporary
    w = W.MainWindow(theme="light", prefs=prefs)
    try:
        assert seen == [(False, "light")]
    finally:
        w.close()
        w.deleteLater()
    assert W.make_workspace(Recording, persist=True, theme="dark") and seen[-1] == (True, "dark")


def test_view_saved_shows_the_save_toast(win, tmp_path):
    """The workspace's viewSaved(path) → the same toast + Show in folder as every save."""
    p = tmp_path / "view.png"
    p.write_bytes(b"png")
    win.ws.viewSaved.emit(str(p))
    pump(0.05)
    t = win.toasts.toasts()[-1]
    assert t.full_text == "Saved view.png" and t.action_button is not None
    t.action_button.click()
    assert win.dialogs.revealed[-1] == p


# --------------------------------------------------------------------------- #
# #2 — a result is installed atomically; zero layers
# --------------------------------------------------------------------------- #
def test_a_workspace_error_is_one_toast_and_never_a_stuck_slice(win, monkeypatch):
    load(win, TILT30)

    def boom(*a, **k):
        raise IndexError("list index out of range")
    monkeypatch.setattr(win.ws, "show_plan", boom)
    slice_and_wait(win)
    assert win.ps is not None and win.inspector.verdict.isVisible()
    assert not win.statusbar_w.job.text().startswith("slicing") and win.header.job_chip.text() != "Slicing"
    fails = [t for t in toasts(win) if t.startswith("The workspace could not show this plan")]
    assert len(fails) == 1 and "IndexError" in fails[0]
    assert not win._ws_has_plan                                  # the shell knows the workspace shows no plan


def test_a_zero_height_mesh_reads_nothing_to_print(win):
    load(win, FLAT)
    slice_and_wait(win)
    ps = win.ps
    assert ps.plan.n_layers == 0
    assert "Nothing to print" in win.inspector.verdict.headline.text()
    assert win.inspector.layer.title.text() == "No layers"
    assert win.statusbar_w.job.text() == "idle" and win.header.job_chip.text() == "Idle"


# --------------------------------------------------------------------------- #
# #4 / #5 / #25 — the gate and the confirmation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("field,text", [("height", "0"), ("height", "abc"), ("scale", "-1")])
def test_an_invalid_size_blocks_with_the_reason(win, field, text):
    load(win, TILT30)
    card = win.model_card
    if field == "scale":
        card.mode.set_current("scale", emit=True)
    type_into(getattr(card, field), "1" if field == "scale" else "200")
    settle(win)
    type_into(getattr(card, field), text)
    settle(win)
    g = win.slice_gate()
    assert not g["enabled"] and g["gate"][0] == "fail"
    name = {"height": "Target height", "scale": "Scale factor"}[field]
    assert name in g["gate"][1]
    bar = win.inspector.action
    assert not bar.primary.isEnabled() and name in bar.primary.toolTip()          # The reason as tooltip


def test_every_disabled_primary_says_why(win):
    bar = win.inspector.action
    assert not bar.primary.isEnabled() and "Open a model" in bar.primary.toolTip()
    win.set_source("param")
    win.struct_card.pad_d.setText("0")
    win.struct_card.pad_d.textEdited.emit("0")
    pump(0.05)
    win._update_action()
    assert not bar.primary.isEnabled() and bar.primary.toolTip()


def test_the_confirmation_takes_enter_and_esc(win, monkeypatch):
    load(win, VERTICAL)
    monkeypatch.setattr(H, "needs_confirmation", lambda est: True)
    assert wait(lambda: win.slice_gate()["enabled"], 90)
    bar = win.inspector.action
    win.begin_slice()
    pump(0.05)
    assert bar.page() == "confirm"
    QTest.keyClick(bar.confirm.b_go, Qt.Key.Key_Escape)
    pump(0.05)
    assert bar.page() == "idle" and win.job is None
    win.begin_slice()
    pump(0.05)
    assert bar.page() == "confirm"
    QTest.keyClick(bar.confirm.b_go, Qt.Key.Key_Return)
    pump(0.05)
    assert win.job is not None or win.ps is not None
    assert wait(lambda: win.job is None, 90)


# --------------------------------------------------------------------------- #
# #12 / #16 — per-source state; export sheets freed
# --------------------------------------------------------------------------- #
def test_each_source_keeps_its_own_result(win):
    load(win, TILT30)
    slice_and_wait(win)
    stl = win.ps
    win.open_export()
    stl_sheet = win._export_sheet
    stl_sheet.close_sheet()
    generate(win, "pad")
    par = win.ps
    assert par.kind == "param" and win._plans["stl"] is stl
    assert win.statusbar_w.model.text() == par.plan.name and win.inspector.stepper.isHidden()
    assert win.inspector.setup_stack.currentWidget() is win.struct_card
    win.set_source("stl")
    assert win.ps is stl and win.statusbar_w.model.text() == stl.plan.name
    assert win.inspector.setup_stack.currentWidget() is win.model_card and not win.inspector.stepper.isHidden()
    win.open_export()
    assert win._export_sheet is stl_sheet                       # the STL sheet is kept for the STL plan
    win._export_sheet.close_sheet()
    win.set_source("param")
    assert win.ps is par
    win.set_source("lib")
    assert win.ps is par                                        # the library saves what was on screen


def test_a_new_model_does_not_touch_the_parametric_result(win):
    generate(win, "pad")
    par = win.ps
    load(win, TILT30)                                            # opening a model switches to the STL source
    assert win.source == "stl" and win.ps is None and win._plans["param"] is par
    assert "not sliced yet" in win.statusbar_w.model.text()
    win.set_source("param")
    assert win.ps is par


def test_a_replaced_export_sheet_is_deleted(win):
    from shiboken6 import isValid
    load(win, TILT30)
    slice_and_wait(win)
    win.open_export()
    old = win._export_sheet
    old.close_sheet()
    type_into(win.model_card.height, "300")
    settle(win)
    slice_and_wait(win)
    win.open_export()
    assert win._export_sheet is not old
    pump(0.05)
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not isValid(old)
    from ajslice.gui.export import ExportSheet
    assert len(win.centralWidget().findChildren(ExportSheet)) == 1


# --------------------------------------------------------------------------- #
# #6 / #9 — band saves follow the inputs; summary.json = the CLI's
# --------------------------------------------------------------------------- #
def _sheet(win):
    load(win, TILT30)
    slice_and_wait(win)
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None and sh.bands is not None, 60)
    settle(win)
    return sh


def test_band_saves_wait_for_valid_current_inputs(win):
    sh = _sheet(win)
    type_into(sh.n_bands, "0")
    pump(0.4)
    assert not sh.b_zip.isEnabled() and not sh.b_bfolder.isEnabled() and not sh.b_rs.isEnabled()
    assert "Bands" in sh.b_zip.toolTip()
    type_into(sh.n_bands, "3")
    assert not sh.b_zip.isEnabled()                             # the debounce: never the previous set
    sh._save_zip()                                              # a save now builds from the inputs on screen first
    with zipfile.ZipFile(win.dialogs.saved[-1]) as zf:
        names = zf.namelist()
    assert any(n.endswith("_B3.lsp") for n in names) and not any(n.endswith("_B4.lsp") for n in names)


def test_summary_json_is_the_cli_file_with_the_bands_on_screen(win):
    sh = _sheet(win)
    type_into(sh.n_bands, "2")
    pump(0.5)
    win.bg.wait_idle(60)
    sh.r_sum.btn.click()
    d = json.loads(win.dialogs.saved[-1].read_text())
    for k in ("lab_route", "cal_box_line", "arc_r_rule", "calculations_note", "estimate", "bands", "run_sheet",
              "band_checklist", "band_new_drawing"):
        assert k in d, k
    assert len(d["bands"]) == 2 and d["estimate"]["n_layers"] == win.ps.plan.n_layers
    type_into(sh.n_bands, "0")                                  # invalid bands: the summary without them
    pump(0.05)
    d = json.loads(sh.summary_json())
    assert "bands" not in d and "estimate" in d
    # v1.3 (2026-11-07), pinned wording changed: the file row's caption is one line; the CLI comparison is
    # its tooltip. Was: assert "geometry" in sh.r_plan.what.text() and "--plan-json" in sh.r_plan.what.text()
    # 2026-12-12 (1.9, K5): the app shows no command line outside Copy CLI, so the tooltip no longer names the
    # `--plan-json` flag; it says in plain words that this is the full plan, not the shorter summary.
    # Was: assert "geometry" in sh.r_plan.what.text() and "--plan-json" in sh.r_plan.what.toolTip()
    tip = sh.r_plan.what.toolTip()
    assert "geometry" in sh.r_plan.what.text() and "geometry" in tip and "summary" in tip and "--" not in tip


# --------------------------------------------------------------------------- #
# #3 / #7 / #15 — the coupon card
# --------------------------------------------------------------------------- #
def test_coupon_files_wait_and_the_map_enlarges(win):
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("coupon", emit=True)
    assert not sc.b_sheet.isEnabled() and "Generate the coupon first" in sc.b_sheet.toolTip()
    assert not sc.b_map.isEnabled() and "Generate the coupon first" in sc.b_map.toolTip()
    generate(win, "coupon")
    assert sc.b_sheet.isEnabled() and sc.b_map.isEnabled() and "Feature map" not in sc.map_view.toolTip()
    assert "Save map" in sc.map_view.toolTip()
    QTest.mouseClick(sc.map_view, Qt.MouseButton.LeftButton)
    pump(0.1)
    sheet = sc._map_sheet
    assert sheet is not None and sheet.isVisible() and not sheet.view.pixmap().isNull()
    assert sheet.view.width() <= sheet.scroll.viewport().width()      # fitted
    sheet.zoom.set_current("full", emit=True)
    assert sheet.view.pixmap().width() == sc._map_pm.width()          # 100 %
    sheet.save_btn.click()
    assert win.dialogs.saved[-1].read_bytes() == sc.coupon["map"]     # the PNG itself, unchanged


def test_an_unreadable_sheet_disables_fit(win, tmp_path):
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("coupon", emit=True)
    bad = tmp_path / "binary.csv"
    bad.write_bytes(b"\xff\xfe\x00\x01")
    win.dialogs.opens.append(str(bad))
    sc.b_load.click()
    assert not sc.b_fit.isEnabled() and "binary.csv" in sc.sheet_name.text() and "unreadable" in sc.sheet_name.text()


# --------------------------------------------------------------------------- #
# #13 — the flags table
# --------------------------------------------------------------------------- #
def test_flags_open_fail_first_then_by_layer(win):
    load(win, TILT30)
    slice_and_wait(win)
    t = win.inspector.flags.table
    rows = [t.source().row(t._proxy.mapToSource(t._proxy.index(i, 0)).row()) for i in range(t._proxy.rowCount())]
    ranks = [{"fail": 0, "warn": 1, "info": 2}[str(r["severity"]).lower()] for r in rows]
    assert ranks == sorted(ranks) and ranks[0] == 0
    fails = [r["k"] for r in rows if str(r["severity"]).lower() == "fail" and r.get("k") is not None]
    assert fails == sorted(fails)
    win.inspector.tabs.setCurrentIndex(1)
    pump(0.05)
    assert t.isColumnHidden(4) == (t.width() < 560)              # coordinates give way in a narrow inspector
    msg_w = t.columnWidth(3)
    assert msg_w >= 0.5 * t.viewport().width()                  # round 2: the code joins the message cell


# --------------------------------------------------------------------------- #
# #17 / #24 — small windows
# --------------------------------------------------------------------------- #
def test_settings_panel_follows_the_window_width_until_the_user_sets_it(win):
    win.resize(1280, 800)
    pump(0.1)
    assert win.settings.isHidden()
    win.resize(1600, 960)
    pump(0.1)
    assert not win.settings.isHidden()
    win.resize(1280, 800)
    pump(0.1)
    win.header.left_btn.click()                                  # the user opens it: it stays
    win.resize(1300, 800)
    pump(0.1)
    assert not win.settings.isHidden()
    win.save_prefs()
    assert str(win.prefs.get("window/left_user")) == "1"


def test_setting_pills_sit_under_the_label_on_every_row(win):
    rows = win.settings.rows()
    for key in ("arc_diameter_um", "layer_height_um", "shutter_cycle_s", "min_trace_um", "scan_speed_mm_s"):
        r = rows[key]
        if r.tag.isHidden():
            continue
        assert r.tag.geometry().top() >= r.label.geometry().bottom(), key
        assert abs(r.tag.geometry().left() - r.label.geometry().left()) <= 2, key


def test_the_summary_split_never_cuts_a_block(win):
    win.resize(1280, 800)
    load(win, TILT30)
    slice_and_wait(win)
    pump(0.2)
    ins = win.inspector
    top = ins.summary_scroll.widget()
    cut = ins.split.sizes()[0] + ins.summary_scroll.verticalScrollBar().value()
    for w in ins._blocks(top):
        y0 = w.mapTo(top, QPoint(0, 0)).y()
        y1 = y0 + w.height()
        assert not (y0 < cut < y1 - 1), (type(w).__name__, y0, y1, cut)
    generate(win, "coupon")                                     # a tall structure form above the layer: same rule
    pump(0.2)
    top = ins.summary_scroll.widget()
    cut = ins.split.sizes()[0] + ins.summary_scroll.verticalScrollBar().value()
    for w in ins._blocks(top):
        y0 = w.mapTo(top, QPoint(0, 0)).y()
        assert not (y0 < cut < y0 + w.height() - 1), (type(w).__name__, y0, w.height(), cut)


# --------------------------------------------------------------------------- #
# #20 / #21 / #23 / #29
# --------------------------------------------------------------------------- #
def test_cancel_slicing_is_in_the_menu(win):
    assert win.a_cancel in win.menu.actions() and not win.a_cancel.isEnabled()


def test_long_paths_elide_in_the_middle_and_toasts_avoid_the_action_bar(win):
    load(win, TILT30)
    slice_and_wait(win)
    folder = "/very/long/folder/" + "x" * 80 + "/run_2026-10-30_final"
    t = win.toast("ok", f"Saved 4 file(s) to {folder}", folder=Path(folder))
    win.toast("fail", "an error that stays until dismissed")
    pump(0.1)
    shown = t.text.text().replace("\u2060", "")                  # word joiners keep the elided path on one line
    assert "…" in shown and shown.startswith("Saved 4 file(s) to /very") and shown.endswith("final")
    assert t.full_text.endswith(folder) and folder in t.text.toolTip()
    root = win.centralWidget()
    bar = win.inspector.action
    bar_r = QRect(bar.mapTo(root, QPoint(0, 0)), bar.size())
    host = win.toasts
    assert not host.geometry().intersects(bar_r)
    for w in win.toasts.toasts():
        assert w.text.heightForWidth(w.text.width()) <= w.text.height() + 1     # no clipped second line


def test_a_model_loads_into_the_status_bar_with_a_broken_preset_table(qapp, tmp_path, monkeypatch):
    from ajslice import model as M
    from ajslice.gui.window import MainWindow, Prefs
    from .test_gui_app import _ws_class
    monkeypatch.setattr(M, "PRESET_ERROR", "cannot read nozzles.json: Expecting value: line 1 column 1", raising=False)
    J.RESULTS.clear()
    w = MainWindow(theme="dark", prefs=Prefs(QSettings(str(tmp_path / "p.ini"), QSettings.Format.IniFormat)),
                   workspace_factory=_ws_class(monkeypatch))
    w.dialogs = StubDialogs(tmp_path)
    w.show()
    try:
        w.open_model(str(TILT30))
        assert wait(lambda: w.model is not None, 30)
        pump(0.3)
        assert "SYNTH_cyl_tilt30" in w.statusbar_w.model.text() and "SYNTH_cyl_tilt30" in w.windowTitle()
        assert not w.inspector.action.primary.isEnabled() and w.inspector.action.primary.toolTip()
    finally:
        w.close()
        w.deleteLater()
        from PySide6.QtCore import QCoreApplication, QEvent
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


# --------------------------------------------------------------------------- #
# round 2 of the blind QA (#30 – #35, #13 / #21 partly)
# --------------------------------------------------------------------------- #
def test_round2_switching_back_resupplies_the_model_before_its_plan(win, monkeypatch):
    """#30: back in Slice STL the workspace gets the loaded model again (show_model) and then the STL plan, in the view
    mode the user left it in."""
    load(win, TILT30)
    slice_and_wait(win)
    win.ws.set_mode("layer")
    generate(win, "pad")
    calls = []
    for name in ("show_model", "show_plan"):
        orig = getattr(win.ws, name)
        monkeypatch.setattr(win.ws, name, lambda *a, _o=orig, _n=name, **k: (calls.append(_n), _o(*a, **k))[1])
    win.set_source("stl")
    assert calls == ["show_model", "show_plan"]
    assert win.ws.mode() == "layer"


def test_round2_parametric_without_a_structure_asks_for_its_own_empty_state(win, monkeypatch):
    """#31: show_empty("param"); its Generate (parametricRequested) generates in Parametric."""
    kinds = []
    monkeypatch.setattr(win.ws, "show_empty", lambda kind="stl": kinds.append(kind))
    win.set_source("param")
    assert kinds == ["param"]
    win.ws.parametricRequested.emit()
    assert wait(lambda: win.ps is not None and win.ps.kind == "param", 60)


def test_round2_cancel_slicing_says_why_it_is_disabled(win):
    """#32"""
    assert not win.a_cancel.isEnabled() and "No slice is running" in win.a_cancel.toolTip()
    assert win.menu.toolTipsVisible()


def test_round2_zero_height_verdict_says_the_model_has_no_height(win):
    """#33: no droplet / min-trace advice for a flat mesh."""
    load(win, FLAT)
    slice_and_wait(win)
    t = win.inspector.verdict.min_text.text()
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (no advice under either name)
    assert "no height" in t and "droplet" not in t and "arc diameter" not in t


def test_round2_new_reset_clears_only_the_source_on_screen(win):
    """#34"""
    generate(win, "pad")
    par = win.ps
    load(win, TILT30)
    slice_and_wait(win)
    win.a_new.trigger()                                          # in Slice STL: the model and its result
    assert win.model is None and win._plans["stl"] is None and win._plans["param"] is par
    win.set_source("param")
    assert win.ps is par
    win.a_new.trigger()                                          # in Parametric: the structure only
    assert win._plans["param"] is None and win.ps is None and win.source == "param"


def test_round2_flag_messages_get_two_lines_in_a_narrow_inspector(win):
    """#13 (partly) and #35: the severity column has its title; below 560 px the message wraps onto two lines."""
    from PySide6.QtGui import QFontMetrics
    from ajslice.gui.widgets import TwoLineDelegate, two_lines
    load(win, TILT30)
    slice_and_wait(win)
    t = win.inspector.flags.table
    # v1.4 (/ R14, 2026-11-08), pinned wording changed: plain column titles. Was: == "severity"
    assert t.model().headerData(0, Qt.Orientation.Horizontal) == "Severity"
    win.inspector.tabs.setCurrentIndex(1)
    pump(0.05)
    assert t.width() < 560
    assert isinstance(t.itemDelegateForColumn(3), TwoLineDelegate)
    fm = QFontMetrics(t.font())
    assert t.verticalHeader().defaultSectionSize() >= 2 * fm.lineSpacing()
    msg = "P000: 30.0° < critical 40° at k=1 (lean from the 2 um layer-height estimate [ASSUMED]; lean (ours))"
    lines = two_lines(msg, fm, 150)
    assert len(lines) == 2 and all(fm.horizontalAdvance(x) <= 150 for x in lines)
    assert msg.startswith(lines[0]) and lines[1].endswith("…")


def test_round2_an_elided_path_fits_the_toast(win):
    """#21 (partly): the elided path is measured with the toast's own font and fits its line."""
    from PySide6.QtGui import QFontMetrics
    folder = "/tmp/" + "a_long_folder_name_for_the_lab_runs/" * 4 + "2026-10-30/SYNTH_cyl_tilt30_d60_h400_bands"
    t = win.toast("ok", f"Saved 4 file(s) to {folder}", folder=Path(folder))
    pump(0.1)
    path = t.text.text().split(" to ", 1)[1]
    assert "…" in path
    assert QFontMetrics(t.text.font()).horizontalAdvance(path) <= t.text.width() - 8
