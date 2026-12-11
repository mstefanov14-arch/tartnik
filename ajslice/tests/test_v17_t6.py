"""WP-T6 (2026-11-16): a closing window takes its pages, scenes, plot items and background pools down in an order Qt
accepts, before the application object goes (the crash at interpreter exit: rc 134 "pure virtual method called" /
rc 139 inside ~QGraphicsScene → clear → ~QGraphicsWidget, after every test of the file had passed).

What is checked: the window's close stops every Background pool of its pages, the workspace's timers and the Echem
page's pool, and closes every pyqtgraph view while its scene lives; the teardowns are safe twice; `gui.app.teardown`
deletes every top-level widget while the QApplication exists; a child process that builds the window, the Echem tab
and a loose Echem page, tears them down that way and exits, exits 0 — and does so with the stress that crashed
deterministically before (every top-level deleted at once in the middle of a session)."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def node_plan():
    from ajslice import lattice as L
    from ajslice.model import ProcessProfile
    return L.lattice("truss", ProcessProfile.from_nozzle("300-LFP"), cell_um=200.0, nx=2, ny=2, nz=1, cell="node",
                     cell_shape="square")


def _window(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from ajslice.gui import window as W
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    prefs = W.Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    return W.MainWindow(theme="dark", prefs=prefs, workspace_factory=lambda: W.make_workspace(
        W.workspace_class(), persist=False, theme="dark"))


def _delete(w) -> None:
    from PySide6.QtCore import QCoreApplication, QEvent
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_the_window_close_stops_every_pool_and_closes_every_plot(app, tmp_path, monkeypatch, node_plan):
    import pyqtgraph as pg
    from ajslice.gui.tasks import Background
    w = _window(tmp_path, monkeypatch)
    try:
        w.show()
        w.ws.show_plan(node_plan, [None] * node_plan.n_layers)
        w.ws.set_echem_enabled(True)
        w.ws.set_mode("echem")
        page = w.ws.echem_page()
        assert page.wait_idle(120)
        pools = w.findChildren(Background)
        views = w.findChildren(pg.GraphicsView)
        assert page.bg in pools and w.bg in pools
        assert len(views) >= 3                       # the layer view + the Echem page's map and cell plots (at least)
        assert not any(getattr(v, "closed", False) for v in views)
        assert w.close()
        assert all(b._closed for b in pools)
        assert all(v.closed for v in views)
        assert not any(t.isActive() for t in (w.ws._ptimer, w.ws._cov_timer, w.ws._cov_poll, w.ws._explain_timer))
        assert not page._cut_timer.isActive()
        w.teardown()                                 # twice: nothing left to do, nothing raised
        w.ws.shutdown()
        page.shutdown()
    finally:
        _delete(w)


def test_a_loose_echem_page_shuts_down_twice(app, node_plan):
    import pyqtgraph as pg
    from ajslice.gui.echem_page import EchemPage
    from ajslice.model import ProcessProfile
    page = EchemPage(gl=False)
    try:
        page.set_design(node_plan, ProcessProfile.from_nozzle("300-LFP"))
        page.refresh()
        assert page.wait_idle(120)
        views = page.findChildren(pg.GraphicsView)
        assert len(views) >= 2
        page.shutdown()
        page.shutdown()
        assert page.bg._closed and all(v.closed for v in views)
    finally:
        _delete(page)


def test_close_plots_counts_each_view_once(app):
    from ajslice.gui.view2d import LayerView, close_plots
    v = LayerView()
    try:
        assert close_plots(v) == 1
        assert close_plots(v) == 0
    finally:
        _delete(v)


CHILD = textwrap.dedent("""
    import faulthandler, os, sys, tempfile
    faulthandler.enable()
    from pathlib import Path
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    app = QApplication([])
    from ajslice import lattice as L
    from ajslice.model import ProcessProfile
    from ajslice.gui import window as W
    from ajslice.gui.app import teardown
    from ajslice.gui.echem_page import EchemPage
    tmp = Path(tempfile.mkdtemp(prefix="t6_child_"))
    os.environ["AJSLICE_LIBRARY"] = str(tmp / "lib")
    lfp = ProcessProfile.from_nozzle("300-LFP")
    plan = L.lattice("truss", lfp, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")
    total = 0
    for rnd in range(int(sys.argv[1])):
        prefs = W.Prefs(QSettings(str(tmp / "prefs.ini"), QSettings.Format.IniFormat))
        w = W.MainWindow(theme="dark", prefs=prefs, workspace_factory=lambda: W.make_workspace(
            W.workspace_class(), persist=False, theme="dark"))
        w.show()
        w.ws.show_plan(plan, [None] * plan.n_layers)
        w.ws.set_echem_enabled(True)
        w.ws.set_mode("echem")
        assert w.ws.echem_page().wait_idle(120)
        page = EchemPage(gl=False)                  # a loose page, as the tests make them
        page.set_design(plan, lfp)
        page.refresh()
        assert page.wait_idle(120)
        if sys.argv[2] == "close":
            w.close()                               # the window's own close first, as the app does
        total += teardown()                         # every top-level widget at once (the stress)
    print("T6 deleted", total, flush=True)
""")


@pytest.mark.parametrize("how", ["close", "stress"])
def test_a_process_that_tears_down_this_way_exits_cleanly(how):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(ROOT) + os.pathsep +
               os.environ.get("PYTHONPATH", ""))
    p = subprocess.run([sys.executable, "-c", CHILD, "2", how], cwd=str(ROOT), env=env, capture_output=True,
                       text=True, timeout=600)
    tail = (p.stdout + p.stderr)[-3000:]
    assert p.returncode == 0, tail
    n = int(p.stdout.split("T6 deleted")[1].split()[0])
    assert n >= 4, tail                                # two windows, two loose pages (and pyqtgraph's menus)
