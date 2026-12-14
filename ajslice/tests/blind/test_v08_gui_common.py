"""
Blind QA (v0.8 desktop app) — shared helpers for the test_v08_gui_* acceptance tests.  No tests live here.

The window is driven the way a user drives it: through its widgets (buttons are clicked, text is typed into the
fields, keys go to the focus widget), with the native file dialogs replaced by stubs that save into the test's tmp
folder.  Offscreen by default (no OpenGL: the 3D panes show their fallback, every other check still runs); under a
display (xvfb) the 3D views are real.  User-level QSettings are redirected to a temp folder for the whole session,
so no test reads or writes the tester's own preferences.

Test data: the committed SYNTHETIC fixtures (fixtures/synthetic) and the generators only.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
FIX = REPO / "fixtures" / "synthetic"
TILT30 = FIX / "SYNTH_cyl_tilt30_d60_h400.stl"          # MANIFEST: ANGLE + OVERHANG FAIL
VERTICAL = FIX / "SYNTH_cyl_vertical_d60_h400.stl"      # 200 layers, no FAIL
BOWL30 = FIX / "SYNTH_bowl30_w50_h100.stl"              # SUPPORT FAIL with an explanation spot
FLAT = FIX / "SYNTH_flat_square_1mm.stl"                # zero height: no layers, no exception (MANIFEST)

_USER_CFG = Path(tempfile.mkdtemp(prefix="ajslice_qa_usercfg_"))


def redirect_user_settings() -> Path:
    """Every QSettings created from now on (the workspace's QSettings("Tartnik", "ajslice") too) lives in a temp
    folder, never in the tester's ~/.config."""
    # 2026-12-13 (1.9): the settings organisation is "Tartnik" (gui/settings_org.py); the redirect covers any name
    for fmt in (QSettings.Format.NativeFormat, QSettings.Format.IniFormat):
        QSettings.setPath(fmt, QSettings.Scope.UserScope, str(_USER_CFG))
    return _USER_CFG


redirect_user_settings()


def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def pump(seconds: float = 0.05) -> None:
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.003)


def wait(cond, timeout_s: float = 60.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pump(0.02)
        if cond():
            return True
    return False


def settle(win, timeout_s: float = 120.0) -> None:
    wait(lambda: not win.bg.busy() and (win.job is None or not win.job.running)
         and not win._settings_timer.isActive() and not win._est_timer.isActive(), timeout_s)
    win.bg.wait_idle(timeout_s)
    pump(0.05)


class StubDialogs:
    """The native dialogs, replaced: saves go to tmp/saves/<suggested name>, folders to tmp/folder, opens pop a queue."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = Path(tmp)
        self.opens: list[str] = []
        self.saved: list[Path] = []
        self.revealed: list[Path] = []
        self.folder_path = self.tmp / "folder"

    def open_path(self, title, start, filt):
        return self.opens.pop(0) if self.opens else None

    def save_path(self, title, start, filt):
        p = self.tmp / "saves" / Path(start).name
        p.parent.mkdir(parents=True, exist_ok=True)
        self.saved.append(p)
        return str(p)

    def folder(self, title, start):
        self.folder_path.mkdir(parents=True, exist_ok=True)
        return str(self.folder_path)

    def reveal(self, path):
        self.revealed.append(Path(path))


def make_window(tmp: Path, *, theme: str = "dark", gl=None, prefs_file: Path | None = None, size=(1600, 960)):
    """The real MainWindow with the real Workspace (persist=False: the workspace keeps no options between tests)."""
    from ajslice.gui.window import MainWindow, Prefs
    from ajslice.gui.workspace import Workspace
    from ajslice.ui import jobs as J
    qapp()
    os.environ["AJSLICE_LIBRARY"] = str(Path(tmp) / "lib")
    J.RESULTS.clear()
    prefs = Prefs(QSettings(str(prefs_file or (Path(tmp) / "prefs.ini")), QSettings.Format.IniFormat))
    w = MainWindow(theme=theme, prefs=prefs, workspace_factory=lambda: Workspace(gl=gl, persist=False, theme=theme or "dark"))
    w.dialogs = StubDialogs(Path(tmp))
    if size:
        w.resize(*size)
    w.show()
    activate(w)
    pump(0.1)
    return w


def activate(w) -> None:
    from PySide6.QtTest import QTest
    w.activateWindow()
    w.raise_()
    if w.windowHandle() is not None:
        w.windowHandle().requestActivate()
    QTest.qWaitForWindowActive(w, 2000)


def close_window(w) -> None:
    if w.job is not None and w.job.running:
        w.job.cancel()
        wait(lambda: not w.job.running, 30)
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(0.05)


@pytest.fixture
def win(tmp_path, request):
    """A new window per test; in a module with SHARED_WINDOW = True one window per module, reset between its tests
    (2026-11-14; ajslice/tests/test_v17_t4.py)."""
    from ajslice.tests import test_v17_t4 as K
    if not K.shared(request):
        w = make_window(tmp_path)
        yield w
        close_window(w)
        return
    own_window, own_slice = K.module_opts(request)
    sw = K.module_window(request, make_window, close_window, StubDialogs)
    w, own = sw.get(tmp_path, request.node.name, own_window=own_window, own_slice=own_slice)
    os.environ["AJSLICE_LIBRARY"] = str(Path(tmp_path) / "lib")       # as make_window leaves it for the test
    if not own:
        activate(w)
    yield w
    if own:
        close_window(w)
    else:
        sw.release()


def press(win, key, mod=None):
    """A real key press goes to the focus widget (the window when nothing has focus)."""
    from PySide6.QtTest import QTest
    target = QApplication.focusWidget() or win
    if mod is None:
        QTest.keyClick(target, key)
    else:
        QTest.keyClick(target, key, mod)
    pump(0.1)
    return target


def type_into(field, text: str) -> None:
    """Typing: the field's text + its textEdited signal (what a key press produces)."""
    field.setFocus()
    field.selectAll()
    field.setText(text)
    field.textEdited.emit(text)
    pump(0.02)


def load(win, path: Path, confirm: bool = True) -> None:
    if confirm:
        win.settings.confirm.setChecked(True)
    win.open_model(str(path))
    assert wait(lambda: win.model is not None, 60), "the model did not load"
    settle(win)


def click_slice(win, timeout_s: float = 180.0) -> None:
    """The action bar's primary button, Continue on the inline confirmation, then wait for the result."""
    settle(win)
    assert wait(lambda: win.inspector.action.primary.isEnabled() and win.slice_gate()["enabled"], 90), \
        win.slice_gate()
    before = win.ps.key if win.ps is not None else None
    for _attempt in range(2):          # (one unexplained no-op click was seen under heavy load; QA report §unchecked)
        win.inspector.action.primary.click()
        pump(0.1)
        if win.inspector.action.page() == "confirm":
            win.inspector.action.confirm.b_go.click()
        assert wait(lambda: win.job is None or not win.job.running, timeout_s)
        settle(win)
        if win.ps is not None and win.ps.key != before:
            break
    assert win.ps is not None and win.ps.key != before, ("no new result", win._job_msg)


def label_texts(widget) -> list[str]:
    return [lbl.text() for lbl in widget.findChildren(QLabel) if lbl.text()]


def visible_text(widget) -> str:
    return " ".join(lbl.text() for lbl in widget.findChildren(QLabel) if lbl.text() and lbl.isVisibleTo(widget))


def tile_values(win) -> dict:
    out = {}
    for t in win.inspector.verdict.tiles:
        if t.isVisible():
            labels = t.findChildren(QLabel)
            out[labels[0].text()] = labels[1].text()
    return out


def cli(*args, cwd: Path = REPO, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "ajslice.cli", *map(str, args)], cwd=str(cwd), capture_output=True,
                          text=True, timeout=timeout)


def toasts(win) -> list[str]:
    return [t.text.text() for t in win.toasts.toasts()]
