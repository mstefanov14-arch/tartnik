"""
WP-T4 (2026-11-14): one window per test module, reset between tests, and the app's slice shared within a file — the
kit the GUI test files use, and the tests of the kit itself.

Allowed by the brief WP-T4 ("one window per module with a reset between tests instead of one per test; demo states
built once per module; the same app cylinder sliced once per file"), by Mike's "Keep the plan" (2026-11-13 09:14: GUI
tests keep slicing through the app; the window's own slice path stays under test) and by T-d (2026-11-12, D-121:
shared runs, each test keeping its own assertions).

How it works
* `SharedWindow` builds one window per module (with the builder the module used per test before).  Before each later
  test the window the last test had is checked (`leftovers`): a model, a structure, a slice job, a sheet or a project
  left there is something the window's own New / Reset never fully takes back (measured 2026-11-14: widgets built on
  first use, the suggestion / orientation memos, the background task counters stay) — that window is closed and the
  test gets a new one, exactly as before.  Otherwise `reset_window` puts it back: running work stopped, other
  top-level windows closed, the settings put back to the preset (`undo.apply_settings_state`), the estimate memos to
  what a new window had, the undo stack, toasts, preferences (the test's own file), panels, theme, size, the library
  folder (the test's own) and the dialog stubs (the test's own folder).
* Then `state(w)` — every widget's shown / enabled / text / value / current page / rows and every plain attribute of
  every object in the window (Qt's own scroll-area chrome and an item view's internals left out) — is compared with
  the module's reference: the same snapshot of its first window after the reset's steps (the first refresh builds,
  hidden, parts of the inspector a just-made window has not built yet).  Any difference: a new window, as before.
  So a test never sees state another test left in the window; the reset only saves time where it is complete.
* The slice: `SharedResults` keeps a copy of each result the app puts in its result cache (`ui.jobs.RESULTS`) and,
  when the app asks that cache for a key an earlier test of the module made, hands it a fresh copy — the app then
  installs it through its own "Same inputs as a slice already made in this session" path in `MainWindow.start_job`.
  So a model at the same inputs is sliced through the app's job once per file.  A test listed in the module's
  `OWN_SLICE` (one whose subject is the job itself) gets nothing from earlier tests.
* A module opts in with ``SHARED_WINDOW = True``; ``OWN_WINDOW = {test name: reason}`` gives a test a window of its
  own, built as before (a test about the window being made, or whose fixtures patch the app before it is made).
"""
from __future__ import annotations

import collections
import copy
import os
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import (QAbstractListModel, QCoreApplication, QEvent, QEventLoop, QObject, QSettings,  # noqa: E402
                            QStringListModel)
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSlider, QAbstractSpinBox,  # noqa: E402
                               QApplication, QComboBox, QLabel, QLineEdit, QPlainTextEdit, QStackedWidget,
                               QTabBar, QTabWidget, QTextEdit, QWidget)

#: builds, reuses and rebuilds in this process (the kit's own tests and the return read these)
STATS: collections.Counter = collections.Counter()
#: the first differences of each rebuild: (module, test, [keys]) — read by the kit's tests and by $AJSLICE_T4_LOG
REBUILDS: list = []


# --------------------------------------------------------------------------- #
# pumping (as the GUI test files do)
# --------------------------------------------------------------------------- #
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


def settle(win, timeout_s: float = 120.0) -> bool:
    ok = wait(lambda: not win.bg.busy() and (win.job is None or not win.job.running)
              and not win._settings_timer.isActive() and not win._est_timer.isActive(), timeout_s)
    win.bg.wait_idle(timeout_s)
    pump(0.05)
    return ok


# --------------------------------------------------------------------------- #
# the window's state, as plain data
# --------------------------------------------------------------------------- #
_SIMPLE = (type(None), bool, int, str)


def _plain(v, tmp: str, depth: int = 0):
    if isinstance(v, str):
        return v.replace(tmp, "<TMP>") if tmp else v
    if isinstance(v, _SIMPLE):
        return v
    if isinstance(v, float):
        return round(v, 9)
    if isinstance(v, Path):
        return _plain(str(v), tmp)
    if isinstance(v, (list, tuple, set, frozenset)) and depth < 3:
        items = [_plain(x, tmp, depth + 1) for x in v]
        if isinstance(v, (set, frozenset)):
            items = sorted(items, key=repr)
        return (type(v).__name__, len(v), tuple(items[:200]))
    if isinstance(v, dict) and depth < 3:
        return ("dict", len(v), tuple(sorted(((repr(_plain(k, tmp, depth + 1)), _plain(x, tmp, depth + 1))
                                              for k, x in list(v.items())[:200]), key=lambda kv: kv[0])))
    if isinstance(v, QObject):
        return ("qobject", type(v).__name__)
    return ("object", type(v).__name__)


def _model_shape(m) -> list:
    """[rows, columns] of an item model; a list model's columnCount is private in PySide (it has one column)."""
    try:
        cols = m.columnCount()
    except TypeError:
        cols = 1 if isinstance(m, QAbstractListModel) else None
    return [m.rowCount(), cols]


def _widget_values(x: QWidget, tmp: str) -> tuple:
    out = [x.isHidden(), x.isEnabled()]
    if isinstance(x, QLabel):
        out.append(x.text())
    if isinstance(x, QAbstractButton):
        out += [x.text(), x.isChecked()]
    if isinstance(x, QLineEdit):
        out += [x.text(), x.placeholderText()]
    if isinstance(x, QAbstractSpinBox):
        out.append(x.text())
    if isinstance(x, QComboBox):
        out += [x.count(), x.currentIndex(), x.currentText()]
    if isinstance(x, QStackedWidget):
        out.append(x.currentIndex())
    if isinstance(x, (QTabWidget, QTabBar)):
        out += [x.count(), x.currentIndex()]
    if isinstance(x, QAbstractSlider):
        out += [x.minimum(), x.maximum(), x.value()]
    if isinstance(x, (QTextEdit, QPlainTextEdit)):
        out.append(x.toPlainText())
    if isinstance(x, QAbstractItemView) and x.model() is not None:
        out += _model_shape(x.model())
    return tuple(_plain(v, tmp) for v in out)


#: Qt's own chrome inside a widget (scroll-area containers and their bars, a tab bar's scroll buttons): made, moved and
#: sized by Qt as the layout needs, never by the app or a test — left out of the state
_QT_CHROME = ("qt_scrollarea_hcontainer", "qt_scrollarea_vcontainer", "ScrollLeftButton", "ScrollRightButton")


def _walk(obj: QObject, path: str, seen: dict, out: dict, tmp: str) -> None:
    counts: collections.Counter = collections.Counter()
    for ch in obj.children():
        if not isinstance(ch, QObject) or ch.objectName() in _QT_CHROME:
            continue
        base = f"{type(ch).__name__}[{ch.objectName()}]"
        counts[base] += 1
        p = f"{path}/{base}#{counts[base]}"
        if id(ch) in seen:
            continue
        seen[id(ch)] = p
        if isinstance(ch, QWidget):
            out["w:" + p] = _widget_values(ch, tmp)
        d = getattr(ch, "__dict__", None)
        if d:
            a = _attrs(d, tmp, type(ch).__name__)
            if a:
                out["a:" + p] = a
        if not isinstance(ch, QAbstractItemView):      # an item view's children are Qt's (its rows are in its value)
            _walk(ch, p, seen, out, tmp)


#: the estimate a card has in flight (its key and its future / job): bookkeeping of work in the background, not what
#: the card shows (that is in its widgets, and its finished estimates are in MEMOS) — not compared
IN_FLIGHT = {"StructureCard": ("_shape_key", "_shape_future"), "LatticePage": ("_job_key", "_job")}


def _attrs(d: dict, tmp: str, cls: str = "") -> tuple:
    skip = IN_FLIGHT.get(cls, ())
    return tuple(sorted((k, _plain(v, tmp)) for k, v in d.items()
                        if not k.startswith("__") and k not in skip and type(v).__name__ != "SignalInstance"))


def state(w, tmp="") -> dict:
    """Everything a test could see of the window, as plain data: each widget (shown / enabled / its text, value, current
    page, rows), every plain attribute of the window and of each object in it, the visible top-level windows.  Widgets
    already handed to deleteLater are deleted first (they are on their way out either way)."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    tmp = str(tmp or "")
    out = {"w:/": _widget_values(w, tmp), "a:/": _attrs(w.__dict__, tmp, type(w).__name__)}
    _walk(w, "", {id(w): "/"}, out, tmp)
    fw = QApplication.focusWidget()
    if fw is not None and (fw is w or w.isAncestorOf(fw)):
        out["focus"] = (type(fw).__name__, fw.objectName())
    else:
        out["focus"] = None
    out["top"] = tuple(sorted(type(t).__name__ for t in QApplication.topLevelWidgets()
                              if t is not w and t.isVisible()))
    out["prefs"] = tuple(sorted((k, _plain(str(w.prefs.s.value(k)), tmp)) for k in w.prefs.s.allKeys()))
    return out


def explain(a: dict, b: dict, k: str) -> str:
    """One difference in words (the key's last two steps): for an object's attributes only those that differ."""
    x, y = a.get(k), b.get(k)
    k = k[:2] + "/".join(k[2:].split("/")[-2:])
    if k.startswith("a:") and isinstance(x, tuple) and isinstance(y, tuple):
        dx, dy = dict(x), dict(y)
        return k + " attrs: " + ", ".join(f"{n}: {dx.get(n)!r:.80} -> {dy.get(n)!r:.80}"
                                          for n in sorted(set(dx) | set(dy)) if dx.get(n) != dy.get(n))
    return f"{k}: {x!r:.150} -> {y!r:.150}"


def differences(a: dict, b: dict) -> list:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _pending(w) -> bool:
    """An estimate the window's cards compute on their own threads (not the window's task queue) still running."""
    for obj in w.findChildren(QObject):
        d = getattr(obj, "__dict__", None) or {}
        f = d.get("_shape_future")
        if f is not None and not f.done():
            return True
        j = d.get("_job")
        if j is not None and getattr(j, "running", False) is True:
            return True
    return False


def settle_all(w, timeout_s: float = 60.0) -> None:
    settle(w, timeout_s)
    wait(lambda: not _pending(w), timeout_s)
    pump(0.05)
    settle(w, timeout_s)


def settled_state(w, tmp, tries: int = 12) -> dict:
    """`state` once the window has stopped changing (work it started in the background has landed)."""
    settle_all(w)
    prev = state(w, tmp)
    for _ in range(tries):
        settle_all(w, 30)
        pump(0.1)
        cur = state(w, tmp)
        if cur == prev:
            return cur
        prev = cur
    return prev


def differences_after(w, tmp, fresh_state: dict, tries: int = 2) -> tuple:
    """(differences, the state compared): from a new window, given background work a few chances to land."""
    now = state(w, tmp)
    diff = differences(fresh_state, now)
    for _ in range(tries):
        if not diff:
            break
        settle_all(w, 30)
        pump(0.15)
        now = state(w, tmp)
        diff = differences(fresh_state, now)
    return diff, now


# --------------------------------------------------------------------------- #
# the reset
# --------------------------------------------------------------------------- #
def leftovers(w) -> list:
    """What a test left that the window's New / Reset does not take back (measured 2026-11-14: after a model was
    loaded, sliced or a sheet opened, a reset window still differs from a new one in widgets made on first use, the
    suggestion / orientation memos and the background task counters) — such a window is replaced, not reset."""
    out = []
    if w.model is not None or w._plans.get("stl") is not None:
        out.append("a model")
    if w._plans.get("param") is not None:
        out.append("a structure")
    if w.last_job is not None or w.job is not None:
        out.append("a slice job")
    if any(getattr(w, a, None) is not None for a in ("_export_sheet", "_save_sheet", "_shortcuts_sheet",
                                                       "_about_sheet", "_opt_sheet", "_calib_sheet")) \
            or getattr(w, "_export_sheets", None):
        out.append("a sheet")
    if getattr(w, "project_path", None) is not None:
        out.append("a project")
    return out


def quiesce(w) -> None:
    """Stop what runs, close what is open (sheets, other top-level windows), answer any question with Discard."""
    w.dialogs.ask = lambda *a, **k: "discard"
    sh = getattr(w, "_opt_sheet", None)
    if sh is not None and getattr(sh, "job", None) is not None:
        try:
            sh.job.cancel()
        except Exception:
            pass
        wait(lambda: sh.job is None or not sh.running(), 20)
    if w.job is not None and w.job.running:
        w.job.cancel()
        wait(lambda: w.job is None or not w.job.running, 30)
    if w.bg.job("generate") is not None:
        w.cancel_generate()
    for t in QApplication.topLevelWidgets():
        if t is not w and t.isVisible():
            t.close()
    settle(w, 60)
    for _ in range(6):
        if not any(s is not None and s.isVisible() for s in (w._export_sheet, w._save_sheet, w._shortcuts_sheet,
                                                              w._about_sheet)):
            break
        w.cancel_or_close()
        pump(0.02)
    w._sync_job()


def reset_window(w, fresh: dict, tmp: Path, dialogs) -> None:
    """Put the window back to what a new one shows (see the module doc); `fresh` is `capture_fresh(w)`."""
    from ajslice.gui.undo import apply_settings_state
    quiesce(w)
    if w.theme != fresh["theme"]:
        w.set_theme(fresh["theme"])
    # (a model, a plan, a job or a sheet left: `leftovers` — the window is replaced, so New / Reset is not needed
    # here; calling it on an empty source would itself build parts a new window has not built yet)
    restore_memos(w, fresh["memos"])                # first: the preset's estimates are then found, not recomputed
    apply_settings_state(w.settings, fresh["settings"])
    settle(w, 60)
    w.undo.stack.clear()
    w._g3_extra_dirty = False
    w._g3_recovery_dirty = False
    w._confirmed_keys.clear()
    w.last_job = None
    for t in w.toasts.toasts():
        t.close_toast()
    own_prefs(w, tmp, fresh["prefs"])
    if w.inspector.isHidden() != fresh["right_hidden"]:
        w.set_panel("right", not fresh["right_hidden"], user=False)
    w._left_user = fresh["left_user"]
    if w.settings.isHidden() != fresh["left_hidden"]:
        w.set_panel("left", not fresh["left_hidden"], user=False)
    if w.a_detail.isChecked() != fresh["engineering"]:
        w.set_engineering(fresh["engineering"], save=False)
    if (w.width(), w.height()) != fresh["size"]:
        w.resize(*fresh["size"])
    w.dialogs = dialogs if dialogs is not None else fresh["dialogs_cls"](w)
    w.library.set_root(str(Path(tmp) / "lib"))
    w.set_source(fresh["source"])
    settle_all(w, 60)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)     # widgets a test replaced: gone
    fw = QApplication.focusWidget()
    if fresh["focus"] is not None:
        w.activateWindow()
        fresh["focus"].setFocus()
    elif fw is not None and (fw is w or w.isAncestorOf(fw)):
        fw.clearFocus()
    pump(0.05)


#: the app's finished-estimate memos (dicts keyed by their inputs): a new window has the ones its first estimates
#: made; the reset puts exactly those contents back (from the module's first window), so a test never sees an
#: estimate an earlier test made
MEMOS = {"MainWindow": ("_est_cache",), "StructureCard": ("_shape_est",), "LatticePage": ("_est",)}


def _memo_objects(w):
    for obj in [w] + w.findChildren(QObject):
        names = MEMOS.get(type(obj).__name__)
        d = getattr(obj, "__dict__", None)
        if names and d:
            for a in names:
                if isinstance(d.get(a), dict):
                    yield type(obj).__name__, a, d[a]


def _memos(w) -> dict:
    return {(c, a): dict(v) for c, a, v in _memo_objects(w)}


def restore_memos(w, memos: dict) -> None:
    for c, a, cur in _memo_objects(w):
        if (c, a) in memos:
            cur.clear()
            cur.update(memos[(c, a)])


def own_prefs(w, tmp, items=None) -> None:
    """The test's own preference file (tmp/prefs.ini), as the per-test window had: holding `items` (default: what the
    window's preferences hold now).  The demos and the window keep files next to it (projects, the registry, user
    presets, recovery), so they land in the test's own folder too."""
    old = w.prefs.s
    if old.format() != QSettings.Format.IniFormat:
        return
    if items is None:
        items = [(k, old.value(k)) for k in old.allKeys()]
    s = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.Format.IniFormat)
    s.clear()
    for k, v in items:
        s.setValue(k, v)
    s.sync()
    w.prefs.s = s
    w._g3_recovery = None                                       # made on first use, next to the preference file


def capture_fresh(w) -> dict:
    from ajslice.gui.undo import settings_state
    s = w.prefs.s
    fw = QApplication.focusWidget()
    return {"dialogs_cls": type(w.dialogs),
            "focus": fw if fw is not None and (fw is w or w.isAncestorOf(fw)) else None,
            "theme": w.theme, "settings": settings_state(w.settings),
            "prefs": [(k, s.value(k)) for k in s.allKeys()], "right_hidden": w.inspector.isHidden(),
            "left_hidden": w.settings.isHidden(), "left_user": w._left_user,
            "engineering": w.a_detail.isChecked(), "size": (w.width(), w.height()), "source": w.source,
            "memos": _memos(w)}


# --------------------------------------------------------------------------- #
# the app's result cache, shared within a module
# --------------------------------------------------------------------------- #
class SharedResults:
    """Shares the app's finished slices within a module.  While installed, the first result the app puts in
    `ui.jobs.RESULTS` for a key is kept (a deep copy, as it was made); when the app later asks its cache for a key it
    does not hold and an earlier test of the module made, the cache is given a fresh deep copy of the kept result
    first — so the app finds it through its own cache path.  `prime(own_slice)` starts a test: the cache emptied, and
    with `own_slice` nothing is served from earlier tests (the test's slices run as jobs).  Within one test the app's
    own cache (three entries) behaves as before: a result the test itself made and the cache then dropped is not
    served again."""

    def __init__(self) -> None:
        from ajslice.ui import jobs as J
        self.J = J
        self.kept: dict = {}
        self.mine: set = set()                    # keys the running test's own slices put
        self.serve = True
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        cache = self.J.RESULTS
        cls = type(cache)

        def put(key, value, _cache=cache):
            if key not in self.kept:
                try:
                    self.kept[key] = copy.deepcopy(value)
                    STATS["results_kept"] += 1
                except Exception:                  # not copyable: that result is simply not shared
                    STATS["results_not_copyable"] += 1
            if not self._served(key):
                self.mine.add(key)
            cls.put(_cache, key, value)

        def get(key, _cache=cache):
            if cls.get(_cache, key) is None and self.serve and key in self.kept and key not in self.mine:
                cls.put(_cache, key, copy.deepcopy(self.kept[key]))
                self._served_keys.add(key)
                STATS["results_served"] += 1
            return cls.get(_cache, key)
        self._served_keys: set = set()
        cache.put, cache.get = put, get
        self._installed = True

    def _served(self, key) -> bool:
        return key in self._served_keys

    def uninstall(self) -> None:
        if self._installed:
            self.J.RESULTS.__dict__.pop("put", None)
            self.J.RESULTS.__dict__.pop("get", None)
            self.J.RESULTS.clear()
            self._installed = False

    def prime(self, own_slice: bool) -> None:
        self.J.RESULTS.clear()
        self.mine = set()
        self._served_keys = set()
        self.serve = not own_slice


# --------------------------------------------------------------------------- #
# one window per module
# --------------------------------------------------------------------------- #
class SharedWindow:
    """`build(tmp) -> window` is the module's own window builder (as its per-test fixture made it); `close(window)`
    its teardown; `dialogs(tmp)` its dialog stubs."""

    def __init__(self, module: str, build, close, dialogs, tmp_root: Path, results=None, home_in_test=False) -> None:
        self.module, self.build, self.close_fn = module, build, close
        self.home_in_test = home_in_test    # a window made for a test is made in the test's own folder (its data too)
        self.dialogs = dialogs if dialogs is not None else (lambda tmp: None)     # None: the window's own kind
        self.tmp_root = Path(tmp_root)
        self.win = None
        self.fresh = None                # this window's own settings, preferences, panels … as made
        self.reference = None            # the module's snapshot of a new window (from its first window)
        self.memos = {}
        self.home = None                 # the tmp folder the window was built with
        self._own_results = results is None
        self.results = results if results is not None else SharedResults()
        self.results.install()

    def _new(self, tmp=None):
        self.discard()
        STATS["built"] += 1
        self.home = Path(tmp) if (self.home_in_test and tmp is not None) else self.tmp_root / f"w{STATS['built']}"
        self.home.mkdir(parents=True, exist_ok=True)
        w = self.build(self.home)
        settle(w, 60)
        w.library.set_root(str(self.home / "lib"))         # as every test's own folder will be set
        self.win = w
        fresh = capture_fresh(w)
        if self.reference is None:
            # the module's reference, from its first window: the reset's own steps once (the first refresh builds,
            # hidden, parts of the inspector a just-made window has not built yet), then the settled snapshot and the
            # finished estimates every reset puts back
            reset_window(w, fresh, self.home, self.dialogs(self.home))
            self.reference = settled_state(w, self.home)
            self.memos = _memos(w)
            fresh = capture_fresh(w)
        fresh["memos"] = self.memos
        self.fresh = fresh
        return w

    def get(self, tmp: Path, test: str, *, own_window: bool = False, own_slice: bool = False):
        """(window, own): the window for one test, in a new window's state, its dialogs and library in `tmp`; `own` =
        a window of the test's own (OWN_WINDOW), which the caller closes."""
        if own_window:
            self.discard()
            STATS["own_window"] += 1
            w = self.build(Path(tmp))
            self.results.prime(True)
            return w, True
        if self.win is None:
            w = self._first(tmp)
        else:
            w = self.win
            left = leftovers(w)
            try:
                if left:                                    # what New / Reset never takes back: no reset tried
                    diff, now = [f"left {', '.join(left)}"], {}
                else:
                    reset_window(w, self.fresh, Path(tmp), self.dialogs(Path(tmp)))
                    diff, now = differences_after(w, tmp, self.reference)
            except Exception as exc:                        # a reset that cannot finish: a new window
                diff, now = [f"reset raised {exc.__class__.__name__}: {exc}"], {}
            if diff:
                STATS["rebuilt"] += 1
                REBUILDS.append((self.module, test, diff[:12]))
                log = os.environ.get("AJSLICE_T4_LOG")
                if log:
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(f"{self.module}::{test} rebuilt, {len(diff)} differences:\n")
                        for k in diff[:60]:
                            f.write("    " + explain(self.reference or {}, now, k)[:400] + "\n")
                w = self._first(tmp)
            else:
                STATS["reused"] += 1
        self.results.prime(own_slice)
        return w, False

    def _first(self, tmp: Path):
        w = self._new(tmp)
        d = self.dialogs(Path(tmp))
        if d is not None:
            w.dialogs = d
        own_prefs(w, tmp)
        w.library.set_root(str(Path(tmp) / "lib"))
        settle(w, 30)
        return w

    def release(self, test: str = "") -> None:
        """A test is done: a window it left with something New / Reset does not take back is closed now, at the
        test's teardown as before (it is not kept open through tests that do not use it)."""
        if self.win is not None and leftovers(self.win):
            STATS["closed_at_teardown"] += 1
            self.discard()

    def discard(self) -> None:
        """Close the window as the per-test fixture closed it (no reference to its objects stays)."""
        self.fresh = None
        if self.win is not None:
            w, self.win = self.win, None
            self.close_fn(w)

    def finish(self) -> None:
        self.discard()
        if self._own_results:
            self.results.uninstall()


_MODULES: dict = {}


def module_window(request, build, close, dialogs) -> SharedWindow:
    """The requesting module's SharedWindow, made on first use and finished when the module's tests are done (found
    through the test's own module node, so a module that only imports `win` gets its own)."""
    node = request.node.getparent(pytest.Module)
    sw = _MODULES.get(node.nodeid)
    if sw is None:
        sw = SharedWindow(node.nodeid, build, close, dialogs,
                          request.getfixturevalue("tmp_path_factory").mktemp("module_window"))
        _MODULES[node.nodeid] = sw

        def fin(nodeid=node.nodeid):
            _MODULES.pop(nodeid, None)
            sw.finish()
        node.addfinalizer(fin)
    return sw


def module_opts(request) -> tuple:
    """(own_window, own_slice) for the requesting test from its module's OWN_WINDOW / OWN_SLICE."""
    name = getattr(request.node, "originalname", None) or request.node.name
    mod = request.module
    return name in getattr(mod, "OWN_WINDOW", {}), name in getattr(mod, "OWN_SLICE", {})


def shared(request) -> bool:
    return bool(getattr(request.module, "SHARED_WINDOW", False))


# --------------------------------------------------------------------------- #
# the kit's own tests (counts of work and state, never seconds)
# --------------------------------------------------------------------------- #
@pytest.fixture
def kit(tmp_path_factory, monkeypatch):
    """A SharedWindow over test_gui_app's window builder, finished after the test; H.run_pipeline counted."""
    from ajslice.tests import test_gui_app as G
    from ajslice.ui import _helpers as H
    from ajslice.ui import jobs as J
    QApplication.instance() or QApplication([])
    runs = []
    real = H.run_pipeline

    def counted(*a, **k):
        runs.append(Path(a[0]).name)
        return real(*a, **k)
    monkeypatch.setattr(H, "run_pipeline", counted)
    monkeypatch.setenv("AJSLICE_GUI_DEV_WORKSPACE", "1")
    J.RESULTS.clear()
    sw = SharedWindow("kit", G._module_build, G._close_win, G.StubDialogs, tmp_path_factory.mktemp("kit"))
    sw.runs = runs
    yield sw
    sw.finish()


def _slice(w, path):
    from ajslice.tests import test_gui_app as G
    G.load(w, path)
    G.slice_and_wait(w)


def test_a_reset_window_reads_as_a_new_one(kit, tmp_path):
    from ajslice.tests import test_gui_app as G
    w, own = kit.get(tmp_path / "a", "a")
    assert not own and STATS["built"] >= 1
    built = STATS["built"]
    G.type_into(w.settings.rows()["clearance_um"].field, "75")
    w.settings.confirm.setChecked(True)
    w.set_panel("right", False)
    w.set_engineering(True)
    w.toast("warn", "a leftover toast")
    pump(0.05)
    assert differences(kit.reference, state(w, tmp_path / "a"))       # the snapshot sees what the test left
    w2, _ = kit.get(tmp_path / "b", "b")
    assert w2 is w and STATS["built"] == built                          # reused, not rebuilt
    assert differences(kit.reference, state(w2, tmp_path / "b")) == []
    assert not w2.toasts.toasts() and not w2.inspector.isHidden() and not w2.a_detail.isChecked()
    assert not w2.settings.confirm.isChecked() and str(w2.prefs.get("ui/engineering", "0")) == "0"
    assert w2.settings.state().prof.clearance_um == G.H.preset_defaults(w2.settings.nozzle())["clearance_um"]
    assert w2.library.root_path() == tmp_path / "b" / "lib" and w2.dialogs.tmp == tmp_path / "b"


def test_a_leftover_the_reset_does_not_undo_gets_a_new_window(kit, tmp_path):
    w, _ = kit.get(tmp_path / "a", "a")
    built, n = STATS["built"], len(REBUILDS)
    w._ws_errors.add(("show_plan", "IndexError"))                      # nothing in the reset clears this set
    w2, _ = kit.get(tmp_path / "b", "b")
    assert w2 is not w and STATS["built"] == built + 1 and len(REBUILDS) == n + 1
    assert REBUILDS[-1][2] == ["a:/"]                                   # the window's own attributes differed
    w3, _ = kit.get(tmp_path / "c", "c")                                # the replacement, left clean: kept
    assert w3 is w2 and differences(kit.reference, state(w3, tmp_path / "c")) == []


def test_a_window_that_had_a_model_is_replaced_not_reset(kit, tmp_path):
    from ajslice.tests import test_gui_app as G
    w, _ = kit.get(tmp_path / "a", "a")
    G.load(w, G.VERTICAL)
    assert leftovers(w) == ["a model"]
    n = len(REBUILDS)
    w2, _ = kit.get(tmp_path / "b", "b")
    assert w2 is not w and w2.model is None and REBUILDS[n][2] == ["left a model"]
    w3, _ = kit.get(tmp_path / "c", "c")                # nothing left: the replacement is reset and kept
    assert w3 is w2 and differences(kit.reference, state(w3, tmp_path / "c")) == []


def test_the_app_slices_a_model_once_and_later_tests_get_it_through_its_cache(kit, tmp_path):
    from ajslice.tests import test_gui_app as G
    w, _ = kit.get(tmp_path / "a", "a")
    _slice(w, G.TILT30)
    first = w.ps
    assert kit.runs == [G.TILT30.name] and first is not None
    n = first.summary["layers"]
    first.summary["layers"] = -1                                        # a test changes what it was given …
    w, _ = kit.get(tmp_path / "b", "b")
    _slice(w, G.TILT30)
    assert kit.runs == [G.TILT30.name]                                  # … the next test: no new run, the cache path
    assert any("from the cache" in t.text.text() for t in w.toasts.toasts())
    assert w.ps.key == first.key and w.ps.summary["layers"] == n   # … and a fresh copy
    w, _ = kit.get(tmp_path / "c", "c", own_slice=True)
    _slice(w, G.TILT30)
    assert kit.runs == [G.TILT30.name, G.TILT30.name]                   # OWN_SLICE: through the job again
    w, own = kit.get(tmp_path / "d", "d", own_window=True)
    try:
        assert own and w is not kit.win
        _slice(w, G.TILT30)
        assert kit.runs == [G.TILT30.name] * 3                          # OWN_WINDOW: a new window, an empty cache
    finally:
        G._close_win(w)


def test_modules_opt_in_and_name_their_own_tests():
    from ajslice.tests import test_gui_app as G
    import ajslice.tests.blind.test_v08_gui_workflow as BW
    assert G.SHARED_WINDOW and BW.SHARED_WINDOW
    for name in list(G.OWN_SLICE) + list(G.OWN_WINDOW):
        assert callable(getattr(G, name, None)), name                  # the lists name real tests


def test_a_window_holding_a_list_model_reads_and_is_reused(tmp_path_factory, monkeypatch, tmp_path):
    """A list view in the window (QStringListModel: columnCount() is private in PySide): `state` reads it and a clean
    test's window is reset and reused, not rebuilt because the snapshot raised (WP-T4 round 2, 2026-11-14)."""
    from PySide6.QtWidgets import QListView
    from ajslice.tests import test_gui_app as G
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("AJSLICE_GUI_DEV_WORKSPACE", "1")

    def build(home):
        w = G._module_build(home)
        v = QListView(w.centralWidget())
        v.setObjectName("t4_list")
        v.setModel(QStringListModel(["a", "b"], v))
        return w
    sw = SharedWindow("list-model", build, G._close_win, G.StubDialogs, tmp_path_factory.mktemp("listkit"))
    try:
        w, _ = sw.get(tmp_path / "a", "a")
        st = state(w, tmp_path / "a")
        assert any(k.endswith("QListView[t4_list]#1") and v[-2:] == (2, 1) for k, v in st.items())
        built, n = STATS["built"], len(REBUILDS)
        w2, _ = sw.get(tmp_path / "b", "b")
        assert w2 is w and STATS["built"] == built and len(REBUILDS) == n
    finally:
        sw.finish()
