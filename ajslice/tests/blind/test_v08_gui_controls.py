"""
Blind QA (v0.8 desktop app) — "no fake controls" (the GUI brief §6, §8 phase 5: "No controls are merely decorative")
and "clear visual feedback for every user interaction" (§5.1): a control is enabled only when it can work, and what
it does is visible.  Shortcuts and the settings search / reset (README *The desktop app*, docs/GUI.md §5).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ajslice.tests.blind.test_v08_gui_common import (TILT30, click_slice, load, press, pump, settle, toasts,  # noqa
                                                     wait, win)  # noqa: F401  (fixture)

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_v08_gui_common.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def _coupon_page(win):
    win.set_source("param")
    win.struct_card.kind.set_current("coupon")
    win.struct_card._kind_picked("coupon")
    pump(0.05)
    return win.struct_card


def test_coupon_sheet_and_map_buttons_wait_for_a_coupon(win):
    sc = _coupon_page(win)
    assert sc.coupon is None
    for b in (sc.b_sheet, sc.b_map):
        if b.isEnabled():
            n_saved, n_toasts = len(win.dialogs.saved), len(toasts(win))
            b.click()
            pump(0.1)
            did = len(win.dialogs.saved) > n_saved or len(toasts(win)) > n_toasts
            assert did, f"'{b.text()}' is enabled before any coupon exists and does nothing when clicked"


def test_fit_is_enabled_only_with_a_readable_sheet(win, tmp_path):
    sc = _coupon_page(win)
    good = tmp_path / "not_a_sheet.csv"
    good.write_text("a,b\n1,2\n")
    win.dialogs.opens.append(str(good))
    sc.b_load.click()
    assert sc.b_fit.isEnabled()
    bad = tmp_path / "binary.csv"
    bad.write_bytes(b"\xff\xfe\x00\x01 not text")
    win.dialogs.opens.append(str(bad))
    sc.b_load.click()
    assert sc.fit_error.isVisible()                                   # "cannot read binary.csv: …"
    assert not sc.b_fit.isEnabled(), "Fit stays enabled for an unreadable sheet (and then does nothing)"
    assert sc.sheet_name.text() != "not_a_sheet.csv", "the label still names the previous sheet"


def test_save_sheet_names_the_next_version_on_first_open(win):
    load(win, TILT30)
    click_slice(win)
    win.open_save_sheet()
    pump(0.1)
    f = win._save_sheet.form
    assert f.save.text() == "Save as v01", f"first open shows {f.save.text()!r}"


def test_save_view_as_png_gives_feedback(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    target = tmp_path / "view.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "PNG (*.png)")))
    load(win, TILT30)
    click_slice(win)
    n = len(toasts(win))
    win.ws.png_btn.click()
    pump(0.2)
    assert target.is_file() and target.stat().st_size > 0
    assert len(toasts(win)) > n, "Save view as PNG… writes the file silently (every other save shows a toast)"


def test_disabled_controls_say_why(win):
    """Empty window: whatever is disabled carries a tooltip with the reason (the GUI's own rule, docs/GUI.md §3.1)."""
    pump(0.1)
    silent = []
    for b in (win.header.export_btn, win.header.save_btn, win.inspector.action.primary):
        if not b.isEnabled() and not b.toolTip().strip():
            silent.append(b.text())
    assert not silent, f"disabled without a reason in the tooltip: {silent}"


def test_window_shortcuts(win):
    win.dialogs.opens.append(str(TILT30))
    win.settings.confirm.setChecked(True)
    C, S = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
    win.a_open.trigger()                                              # Ctrl+O (the action the key is bound to)
    assert wait(lambda: win.model is not None, 60)
    settle(win)
    assert "Ctrl+O" in [s.toString() for s in win.a_open.shortcuts()]
    assert {s.toString() for s in win.a_primary.shortcuts()} >= {"Ctrl+Return"}
    win.a_primary.trigger()
    assert wait(lambda: win.ps is not None, 120)
    settle(win)
    # v1.1 G4 (D6): F1 opens the user guide at this panel's section; the shortcuts list moved to Ctrl+/
    for act, keys in ((win.a_export, "Ctrl+E"), (win.a_save_lib, "Ctrl+Shift+S"), (win.a_keys, "Ctrl+/"),
                      (win.a_help, "F1"), (win.a_new, "Ctrl+N"), (win.a_theme, "Ctrl+Shift+L"),
                      (win.a_search, "Ctrl+F")):
        assert keys in [s.toString() for s in act.shortcuts()], act.text()
    win.a_export.trigger()
    assert win._export_sheet.isVisible()
    win._export_sheet.close_sheet()
    win.a_keys.trigger()
    assert win._shortcuts_sheet.isVisible()
    win._shortcuts_sheet.close_sheet()
    for i, src in enumerate(("stl", "param", "lib")):
        win.a_src[i].trigger()
        assert win.source == src
    win.a_src[0].trigger()
    win.a_left.trigger()
    assert not win.settings.isVisible()
    win.a_left.trigger()
    assert win.settings.isVisible()
    win.a_theme.trigger()
    assert win.theme == "light"
    win.a_theme.trigger()
    win.a_new.trigger()
    assert win.model is None and win.ps is None


def test_workspace_keys_and_exact_layer_box(win):
    load(win, TILT30)
    click_slice(win)
    ws = win.ws
    ws.setFocus()
    pump(0.05)
    if QApplication.focusWidget() is None:
        pytest.skip("no keyboard focus on this platform (offscreen)")
    press(win, Qt.Key.Key_Right)
    assert ws.layer() == 1
    press(win, Qt.Key.Key_PageUp)
    assert ws.layer() == 11
    press(win, Qt.Key.Key_End)
    assert ws.layer() == win.ps.plan.n_layers - 1
    press(win, Qt.Key.Key_3)
    assert ws.mode() == "layer"
    # typing a layer number into the exact-layer box must not switch the view (digits 1–4 are view keys)
    spin = ws.nav.spin
    spin.setFocus()
    spin.lineEdit().selectAll()
    from PySide6.QtTest import QTest
    QTest.keyClicks(spin.lineEdit(), "12")
    QTest.keyClick(spin.lineEdit(), Qt.Key.Key_Return)
    pump(0.2)
    assert ws.layer() == 12 and ws.mode() == "layer"


def test_settings_search_and_reset(win):
    from ajslice.tests.blind.test_v08_gui_common import type_into
    s = win.settings
    s.search.setText("clearance")
    pump(0.05)
    shown = {getattr(r, "key", None) for rows in s._group_rows.values() for r in rows if r.isVisible()}
    assert {"clearance_um", "leaning_clearance_um"} <= shown
    assert "arc_diameter_um" not in shown
    s.search.setText("")
    row = s.rows()["clearance_um"]
    type_into(row.field, "75")
    assert s.state().prof.clearance_um == 75.0 and "1 changed" in s._changed_lbl.text()
    row.resetRequested.emit()
    pump(0.05)
    assert s.state().prof.clearance_um == 60.0 and s._changed_lbl.text() == ""


def test_settings_search_without_a_match_says_so(win):
    from PySide6.QtWidgets import QLabel
    s = win.settings
    s.search.setText("no such setting zzz")
    pump(0.05)
    assert not any(g.isVisible() for g in s.groups().values())
    said = [lbl.text() for lbl in s.findChildren(QLabel) if lbl.isVisible() and "match" in lbl.text().lower()]
    assert said, "a search with no match leaves the panel empty without saying so"
