"""
v1.7.2 GUI UX tests (Builder W1-C):
- Header Tools menu actions & compact collapsing
- Ctrl+K Command Palette open, live filter, keyboard navigation, Enter execution, ShortcutsSheet entry
- Zero-height verdict honest advice (QA #33)
- Disabled Cancel slicing tooltip (QA #32)
- Toast right-edge path clipping fix (QA #21)
- Safe cooperative CancelToken in gui/tasks.py (no PyThreadState_SetAsyncExc)
- MainWindow mixin decomposition (V11PMixin, V11G4Mixin, ProjectMixin) intact
"""
from __future__ import annotations

import inspect
import os
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QRect, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QFontMetrics  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMainWindow, QWidget  # noqa: E402


@pytest.fixture
def ux_win(tmp_path, monkeypatch):
    from .test_gui_app import StubDialogs, _ws_class, pump, qapp  # noqa: F401
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    from ajslice.gui.window import MainWindow, Prefs
    prefs = Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    w = MainWindow(theme="dark", library=str(tmp_path / "lib"), prefs=prefs, workspace_factory=_ws_class(monkeypatch))
    w.dialogs = StubDialogs(tmp_path)
    w.resize(1600, 960)
    w.show()
    pump(0.1)
    yield w
    w.dialogs.ask = lambda *a, **k: "discard"
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(0.05)


def test_mainwindow_mixin_decomposition_intact(ux_win):
    from ajslice.gui.g4_bridge import V11G4Mixin, _G4CloseWatch
    from ajslice.gui.menu_actions import V11PMixin
    from ajslice.gui.project import ProjectMixin
    from ajslice.gui.window import MainWindow
    assert issubclass(MainWindow, (V11PMixin, V11G4Mixin, ProjectMixin, QMainWindow))
    for attr in ("_init_v11_p", "_init_v11_g4", "open_batch", "open_whats_new", "open_presets",
                 "open_report", "open_log", "open_prints", "open_help"):
        assert callable(getattr(ux_win, attr, None)), attr
    assert isinstance(ux_win._g4_close_watch, _G4CloseWatch)
    with pytest.raises(RuntimeError):
        # _dev_workspace fallback is retired
        import ajslice.gui.window as W
        import importlib.util
        old_find = importlib.util.find_spec
        try:
            importlib.util.find_spec = lambda name, *a, **k: None if name == "ajslice.gui.workspace" else old_find(name, *a, **k)
            W.workspace_class()
        finally:
            importlib.util.find_spec = old_find


def test_header_tools_menu_actions_and_compact(ux_win):
    h = ux_win.header
    assert h.tools_btn.text() == "Tools"
    acts = [a for a in h.tools_menu.actions() if not a.isSeparator()]
    texts = [a.text() for a in acts]
    for expected in ("Optimize for AJ…", "Calibrate from images…", "Batch…", "Presets && inks…",
                     "Log this print…", "Prints…", "Multi-material…"):
        assert expected in texts, texts

    h.set_compact(True)
    assert h.tools_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    h.set_compact(False)
    assert h.tools_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon

    # Multi-material… opens MultiMaterialSheet cleanly
    ux_win.a_multi.trigger()
    assert ux_win._multi_sheet is not None and ux_win._multi_sheet.isVisible()
    ux_win._multi_sheet.close_sheet()


def test_command_palette_open_filter_and_execute(ux_win):
    from ajslice.gui.palette import CommandPaletteSheet
    from ajslice.gui.sheets import APP_KEYS
    assert any(k == "Ctrl+K" for k, _ in APP_KEYS)
    assert [s.toString() for s in ux_win.a_palette.shortcuts()] == ["Ctrl+K"]

    sh = ux_win.open_palette()
    assert isinstance(sh, CommandPaletteSheet) and sh.isVisible()
    assert sh.list.count() >= 10

    sh.search.setText("keyboard shortcuts")
    assert sh.list.count() >= 1
    assert "Keyboard shortcuts" in sh.list.currentItem().text()

    QTest.keyClick(sh.search, Qt.Key.Key_Return)
    assert not sh.isVisible()
    assert ux_win._shortcuts_sheet is not None and ux_win._shortcuts_sheet.isVisible()
    ux_win._shortcuts_sheet.close_sheet()


def test_qa32_disabled_cancel_slicing_tooltip(ux_win):
    assert not ux_win.a_cancel.isEnabled()
    assert "No slice is running" in ux_win.a_cancel.toolTip()
    assert ux_win.menu.toolTipsVisible()


def test_qa33_zero_height_verdict_honest_advice(ux_win):
    from ajslice.gui.adapters import Tile, Verdict
    from ajslice.gui.inspector import VerdictView
    v = Verdict(
        kind="empty",
        headline="Nothing to print at this size.",
        reasons=[],
        tiles=[Tile("Layers", "0"), Tile("Predicted features", "0")],
        counts_line="",
        time_line=None,
        checks=[],
        min_size={"height_um": 50.0, "text": "Misleading min printable scale advice"},
        plain_note=None,
        plain_headline="Nothing to print at this size.",
    )
    view = VerdictView()
    view.show_verdict(v)
    assert view.min_text.isVisibleTo(view)
    assert view.min_text.text() == "This mesh has zero height — nothing to slice."
    assert not view.min_btn.isVisibleTo(view)
    view.deleteLater()


def test_qa21_toast_fits_without_right_edge_clipping(ux_win):
    from ajslice.gui.widgets import Toast, ToastHost
    root = QWidget()
    root.resize(1440, 900)
    col = QRect(1080, 40, 360, 700)
    host = ToastHost(root, region=lambda: col)
    root.show()
    folder = "/tmp/" + "a_very_long_folder_name/" * 6 + "run_2026-10-30_final"
    t = host.show_toast("ok", f"Saved 4 file(s) to {folder}")
    QCoreApplication.processEvents()
    assert t.width() == 344 < Toast.WIDTH
    assert t.layout().sizeHint().width() <= t.width()
    path = t.text.text().split(" to ", 1)[1]
    assert QFontMetrics(t.text.font()).horizontalAdvance(path) <= t.text.width() - 8
    root.close()
    root.deleteLater()


def test_safe_cooperative_cancel_token_in_tasks():
    import threading
    from ajslice.gui import tasks
    src = inspect.getsource(tasks)
    assert "PyThreadState_SetAsyncExc" not in src and "ctypes" not in src

    from ajslice.gui.tasks import Background, CancelToken, JobCancelled, ThreadJob

    gate = threading.Event()
    ev_ready = threading.Event()
    holder: list[ThreadJob] = []

    def coop():
        gate.wait(2.0)
        job = holder[0]
        tok: CancelToken = job.cancel_token
        ev_ready.set()
        while not job.cancel_event.is_set():
            time.sleep(0.01)
        tok.check()
        return 1

    j = ThreadJob(coop)
    holder.append(j)
    gate.set()
    assert ev_ready.wait(2.0)
    assert j.running
    assert j.cancel() is True
    assert j.cancel_event.is_set()
    assert j.join(2.0)
    assert isinstance(j.future.exception(), JobCancelled)
    assert j.cancel() is False

    # Background.submit_job / cancel / wait_idle
    bg = Background()
    seen_done = []
    seen_err = []
    bg_gate = threading.Event()

    def bg_coop():
        bg_gate.wait(2.0)
        job = bg.job("coop")
        while job is not None and not job.cancel_event.is_set():
            time.sleep(0.01)
        return "done"

    bg.submit_job("coop", bg_coop, on_done=seen_done.append, on_error=seen_err.append)
    bg_gate.set()
    time.sleep(0.05)
    assert bg.cancel("coop") is True
    assert bg.wait_idle(2.0)
    assert not seen_done and not seen_err
    bg.shutdown()
