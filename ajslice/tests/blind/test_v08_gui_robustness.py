"""
Blind QA (v0.8 desktop app) — robustness (brief §5 "clear error, warning and success states", QA brief item 5): bad
files, impossible sizes, a zero-height mesh, theme switching mid-result, closing and reopening (QSettings), the
OpenGL fallback (docs/GUI_VIEWPORTS.md), the headless screenshot mode's promise not to touch the user's preferences.
"""
from __future__ import annotations

import sys
import threading

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402

from ajslice.tests.blind.test_v08_gui_common import (FLAT, TILT30, VERTICAL, close_window, click_slice, load,  # noqa
                                                     make_window, pump, redirect_user_settings, settle, toasts,
                                                     type_into, visible_text, wait, win)  # noqa: F401  (fixture)

#: work-package (2026-11-14; brief work-package, T-d, maintainer "Keep the plan" recorded date): one window for this module, reset
#: between tests, and the app's slices shared (test_v08_gui_common.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


@pytest.mark.parametrize("content", [b"", b"this is not a mesh\n", b"\x00\x01\x02" * 400])
def test_unreadable_mesh_is_one_line_and_the_previous_model_stays(win, tmp_path, content):
    load(win, VERTICAL)
    bad = tmp_path / "bad.stl"
    bad.write_bytes(content)
    win.open_model(str(bad))
    settle(win)
    assert win.model is not None and win.model.disp == VERTICAL.name
    assert any(t.startswith("cannot read bad.stl") for t in toasts(win))


def test_dropped_non_mesh_is_refused_with_a_message(win, tmp_path):
    p = tmp_path / "picture.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    win.ws.fileDropped.emit(str(p))
    pump(0.1)
    assert win.model is None
    assert any("not a mesh" in t for t in toasts(win))


@pytest.mark.parametrize("text", ["0", "-5", "abc"])
def test_an_invalid_target_height_blocks_the_slice(win, text):
    """CLI: a height ≤ 0 is bad input (exit 2).  The settings panel blocks on an invalid field; the size box must too —
    otherwise the slice runs at the last valid size while the box shows the error."""
    load(win, TILT30)
    type_into(win.model_card.height, "200")
    settle(win)
    type_into(win.model_card.height, text)
    settle(win)
    assert not win.model_card.height.isValid()
    assert not win.inspector.action.primary.isEnabled(), \
        f"Slice is enabled while the target height reads {text!r} (it would slice at {win.est['height_mm'] * 1000:g} µm)"


def test_zero_height_mesh_does_not_crash(win, monkeypatch):
    """MANIFEST: SYNTH_flat_square_1mm → 'no layers, 0 features, zero-height note, no exception'."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: errors.append(f"{t.__name__}: {e}"))
    monkeypatch.setattr(threading, "excepthook", lambda a: errors.append(f"{a.exc_type.__name__}: {a.exc_value}"))
    load(win, FLAT)
    if win.inspector.action.primary.isEnabled():
        win.inspector.action.primary.click()
        wait(lambda: win.job is None, 60)
        pump(0.3)
        assert not errors, errors
        assert not win.statusbar_w.job.text().startswith("slicing"), win.statusbar_w.job.text()
        assert win.header.job_chip.text() != "Slicing"
        assert win.inspector.verdict.isVisible() or win._job_msg is not None
    else:
        assert "layer" in visible_text(win.inspector.action).lower()   # says why there is nothing to slice


def _plot_bg(win) -> str:
    img = win.ws.layer_view.grab().toImage()
    return img.pixelColor(img.width() // 2 + 37, img.height() // 3 + 11).name()


def test_theme_switch_retints_the_2d_layer_view(tmp_path):
    from ajslice.gui import tokens as T
    dark = make_window(tmp_path / "d", theme="dark")
    light = make_window(tmp_path / "l", theme="light")
    try:
        for w in (dark, light):
            load(w, TILT30)
            click_slice(w)
            w.ws.set_mode("layer")
            pump(0.3)
        light_bg, dark_bg = _plot_bg(light), _plot_bg(dark)
        assert light_bg != dark_bg
        dark.set_theme("light")
        pump(0.5)
        assert _plot_bg(dark) == light_bg, "after Ctrl+Shift+L the 2D view keeps the dark plot background"
    finally:
        close_window(dark)
        close_window(light)


def test_close_and_reopen_restores_the_window(tmp_path):
    prefs = tmp_path / "prefs.ini"
    w = make_window(tmp_path, theme="dark", prefs_file=prefs, size=(1440, 900))
    load(w, VERTICAL)
    w.set_theme("light")
    w.set_panel("left", False)
    from ajslice.ui import _helpers as H
    w.settings.set_nozzle(next(n for n in H.nozzle_options() if str(n) == "150"))
    close_window(w)
    w2 = make_window(tmp_path, theme=None, prefs_file=prefs, size=None)
    try:
        assert w2.theme == "light"
        assert not w2.settings.isVisible()
        from PySide6.QtWidgets import QApplication
        scr = QApplication.primaryScreen().availableGeometry()
        if scr.width() >= 1440 and scr.height() >= 900:          # offscreen's 800×600 screen clamps the geometry
            assert (w2.width(), w2.height()) == (1440, 900)
        assert str(w2.settings.nozzle()) == "150"
        assert str(VERTICAL) in w2.prefs.recent()
    finally:
        close_window(w2)


def test_without_opengl_the_2d_view_and_the_workflow_still_work(tmp_path):
    w = make_window(tmp_path, gl=False)
    try:
        load(w, TILT30)
        assert "3D views need OpenGL 2.1" in visible_text(w.ws.model_view)
        click_slice(w)
        assert w.ps is not None and w.ws.mode() == "split"
        assert "camera" not in w.ws._tool_groups()
        w.ws.set_layer(10)
        assert wait(lambda: w.inspector.layer.title.text() == "Layer 10", 5)
    finally:
        close_window(w)


def test_minimum_window_size(win):
    from ajslice.gui import tokens as T
    win.resize(400, 300)
    pump(0.2)
    assert (win.width(), win.height()) == (T.SIZE["min_window_w"], T.SIZE["min_window_h"])


def test_headless_screenshot_does_not_use_the_users_workspace_options(tmp_path, monkeypatch):
    """app.py: in --screenshot mode 'never touch the user's preferences'.  The workspace's own options (QSettings
    PanatLab/ajslice, group workspace) must not change the picture either."""
    import ajslice.gui.app as GA
    import ajslice.gui.window as W
    redirect_user_settings()
    s = QSettings("PanatLab", "ajslice")
    s.setValue("workspace/zscale", 20)
    s.setValue("workspace/ghost", False)
    s.sync()
    seen = {}
    orig = W.MainWindow.__init__

    def spy(self, *a, **k):
        orig(self, *a, **k)
        seen["win"] = self

    monkeypatch.setattr(W.MainWindow, "__init__", spy)
    monkeypatch.setenv("AJSLICE_LOG", str(tmp_path / "gui.log"))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    try:
        rc = GA.main(["--screenshot", str(tmp_path / "shot.png"), "--size", "1200x760", "--demo", "empty"])
        assert rc == 0
        ws = seen["win"].ws
        assert ws.z_btn.text() == "Z ×1", f"the screenshot used the user's saved Z scale ({ws.z_btn.text()})"
    finally:
        s.remove("workspace")
        s.sync()
        if "win" in seen:
            close_window(seen["win"])
