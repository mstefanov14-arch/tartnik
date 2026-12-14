"""
ajslice.gui.app — `python -m ajslice.gui`: the native desktop application (v0.8).

    python -m ajslice.gui [--theme dark|light] [--library DIR]
    python -m ajslice.gui --screenshot out.png --size 1920x1080 [--demo NAME] [--theme light]   (headless pictures)

Environment: AJSLICE_NOZZLES (the preset table), AJSLICE_LIBRARY (the library root), AJSLICE_LOG (the log file).

Packaging (Windows `Tartnik.exe` = `pythonw.exe -m ajslice.gui`, no console): when `sys.stdout` / `sys.stderr` are
None, logging goes to a rotating file (AJSLICE_LOG, else `<AppLocalData>/ajslice_gui.log`, e.g.
%LOCALAPPDATA%\\ajslice\\ajslice_gui.log) and the None streams are replaced by os.devnull so no print can fail.  The
log file is written in every case.  `sys.excepthook` and `threading.excepthook` log the traceback and show a short
message box ("ajslice hit an error — details in <log>"); the window never closes silently.
Exit codes: 0 = a normal quit, 2 = a startup failure (logged; a message box says where the log is).
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Optional, Sequence

log = logging.getLogger("ajslice.gui")
LOG_PATH: Optional[Path] = None
_SHOW_BOXES = True
_notifier = None


# --------------------------------------------------------------------------- #
# logging + crash visibility
# --------------------------------------------------------------------------- #
def log_path() -> Path:
    env = os.environ.get("AJSLICE_LOG")
    if env:
        return Path(env).expanduser()
    try:
        from PySide6.QtCore import QCoreApplication, QStandardPaths
        if not QCoreApplication.applicationName():
            QCoreApplication.setApplicationName("ajslice")
        d = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        if d:
            return Path(d) / "ajslice_gui.log"
    except Exception:
        pass
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "ajslice" / "ajslice_gui.log"


def setup_logging() -> tuple[Path, bool]:
    """A rotating log file (always) + the console when there is one.  Returns (log path, had a console)."""
    global LOG_PATH
    console = sys.stdout is not None and sys.stderr is not None
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    path = log_path()
    root = logging.getLogger()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s  %(message)s"))
        fh.setLevel(logging.INFO)
        fh._ajslice_gui = True                                  # type: ignore[attr-defined]
        for h in [h for h in root.handlers if getattr(h, "_ajslice_gui", False)]:
            root.removeHandler(h)                               # a second main() in one process logs to ITS file
            h.close()
        root.addHandler(fh)
    except OSError:
        pass
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    pkg = logging.getLogger("ajslice")                          # the CLI's main() sets it to WARNING in-process
    if pkg.level > logging.INFO:                                # (seen in a full-suite run): the app's file wants INFO
        pkg.setLevel(logging.INFO)
    if console:
        from ..services import jobs as J
        J.configure_logging()                                   # progress lines in the console, as before
    LOG_PATH = path
    return path, console


def _error_box(text: str) -> None:
    if not _SHOW_BOXES:
        return
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is None:
            return
        QMessageBox.critical(QApplication.activeWindow(), "Tartnik", text)
    except Exception:
        pass


def _windows_app_id() -> None:
    """Windows: an explicit AppUserModelID, so the taskbar shows the window's own icon (not python's) and groups
    Tartnik windows together.  Called before the QApplication exists; a no-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Tartnik.ajslice.desktop")
    except Exception:
        pass


def _brand(app) -> None:
    """v1.2 (2026-11-05): the logo as the window icon.  The window titles say Tartnik themselves;
    `setApplicationDisplayName` is NOT used (Qt would append " — Tartnik" to every native title bar a second time).
    `applicationName` stays "ajslice", so settings and data folders are found where 1.1 left them."""
    try:
        from PySide6.QtGui import QIcon
        from ..appinfo import APP_ICONS
        icon = QIcon()
        for f in APP_ICONS:
            if f.is_file():
                icon.addFile(str(f))
        if not icon.isNull():
            app.setWindowIcon(icon)
    except Exception:                                   # cosmetic: never stops the app
        log.debug("branding failed", exc_info=True)


def _report(exc_type, exc, tb, where: str = "") -> None:
    log.error("unhandled exception%s:\n%s", f" in {where}" if where else "",
              "".join(traceback.format_exception(exc_type, exc, tb)))
    msg = f"Tartnik hit an error — details in {LOG_PATH}\n\n{exc_type.__name__}: {exc}"
    if threading.current_thread() is threading.main_thread():
        _error_box(msg)
    elif _notifier is not None:
        _notifier.error.emit(msg)                              # queued to the main thread


def install_hooks() -> None:
    global _notifier
    from PySide6.QtCore import QObject, Signal

    class _Notifier(QObject):
        error = Signal(str)
    _notifier = _Notifier()
    _notifier.error.connect(_error_box)
    sys.excepthook = lambda t, e, tb: _report(t, e, tb)
    threading.excepthook = lambda a: _report(a.exc_type, a.exc_value, a.exc_traceback,
                                             getattr(a.thread, "name", "a thread"))


# --------------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    from .demo import DEMOS
    ap = argparse.ArgumentParser(prog="python -m ajslice.gui", description="Tartnik (ajslice) desktop application")
    ap.add_argument("--theme", choices=("dark", "light"), default=None, help="colour theme (default: the last one)")
    ap.add_argument("--library", default=None, help="library root folder (default: $AJSLICE_LIBRARY or ./library)")
    ap.add_argument("--screenshot", default=None, metavar="PATH", help="render one picture headless and exit")
    ap.add_argument("--size", default="1920x1080", metavar="WxH", help="window size for --screenshot")
    ap.add_argument("--demo", default="empty", choices=sorted(DEMOS), help="the state --screenshot shows")
    # v1.1 Phase 3 (G3): a file to open — a double-click on an .ajslice project (the installer passes "%1") or a mesh
    ap.add_argument("path", nargs="?", default=None, help="an .ajslice project or a mesh (STL, OBJ, PLY, OFF) to "
                                                         "open")
    return ap.parse_args(list(argv) if argv is not None else None)


def open_at_start(win, path: Optional[str]) -> Optional[str]:
    """v1.1 Phase 3 (G3): "Recover the unsaved project from HH:MM?" when the last session crashed; then the file given
    on the command line (an .ajslice project — a double-click — or a mesh).  A recovered project wins: the file is not
    opened over it (a toast says so).  Returns what was opened ("recovered" | "project" | "model" | None)."""
    ans = None
    try:
        ans = win.check_recovery()
    except Exception:
        log.exception("recovery check")
    if not path:
        return "recovered" if ans == "recover" else None
    p = Path(path).expanduser()
    if ans == "recover":
        win.toast("info", f"The recovered project is open — {p.name} was not opened over it (open it from the menu).")
        return "recovered"
    if not p.is_file():
        win.toast("fail", f"{p}: no such file")
        return None
    if p.suffix.lower() == ".ajslice":
        win.open_project(str(p))
        return "project"
    win.open_model(str(p))
    return "model"


def _size(text: str) -> tuple[int, int]:
    w, _, h = text.lower().partition("x")
    return int(w), int(h)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    global _SHOW_BOXES
    path, _console = setup_logging()
    try:
        args = parse_args(argv)
    except SystemExit as exc:                                   # --help / bad arguments
        return int(exc.code or 0)
    shot = args.screenshot is not None
    if shot or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        _SHOW_BOXES = False
    try:
        from PySide6.QtCore import QCoreApplication, QSettings
        from PySide6.QtWidgets import QApplication
        QCoreApplication.setApplicationName("ajslice")          # settings / data folders keep the package name
        _windows_app_id()
        own_app = QApplication.instance() is None               # (in-process callers keep their own widgets)
        app = QApplication.instance() or QApplication([sys.argv[0] if sys.argv else "ajslice"])
        _brand(app)
        install_hooks()
        from .window import MainWindow, Prefs
        log.info("Tartnik desktop starting (log: %s)", path)
        prefs = None
        if shot:                                                # never touch the user's preferences
            import tempfile
            prefs = Prefs(QSettings(str(Path(tempfile.mkdtemp(prefix="ajslice_shot_")) / "prefs.ini"),
                                    QSettings.Format.IniFormat))
        win = MainWindow(theme=args.theme, library=args.library, prefs=prefs)
    except Exception as exc:
        log.error("startup failed:\n%s", traceback.format_exc())
        _error_box(f"Tartnik could not start — details in {path}\n\n{exc.__class__.__name__}: {exc}")
        if sys.stderr is not None:
            print(f"error: Tartnik could not start: {exc} (log: {path})", file=sys.stderr)
        return 2
    if shot:
        from .demo import screenshot
        try:
            ok = screenshot(win, args.demo, Path(args.screenshot), _size(args.size))
        except Exception:
            log.error("screenshot failed:\n%s", traceback.format_exc())
            print(traceback.format_exc(), file=sys.stderr)
            return 2
        if own_app:                                             # (an in-process caller's QApplication: the window
            teardown(win)                                       # stays the caller's to read and close, as in 1.6)
        return 0 if ok else 2
    win.show()
    from PySide6.QtCore import QTimer
    QTimer.singleShot(400, lambda: open_at_start(win, args.path))   # v1.1 Phase 3 (G3): recovery, then the file
    rc = int(app.exec())
    teardown(win, everything=own_app)
    return rc


def teardown(win=None, everything: bool = True) -> int:
    """After the event loop: every top-level widget (the window first; only `win` when not `everything`) is taken
    down — its own teardown / shutdown (pools, then plots' scenes), its pyqtgraph views closed — and deleted, and
    Python's reference cycles collected, while the QApplication still exists, so nothing is left for interpreter exit
    to destroy in no particular order. Returns the number of top-level widgets deleted."""
    import gc
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid
    from .view2d import close_plots
    app = QApplication.instance()
    if app is None:
        return 0
    tops = [win] if win is not None else []
    if everything or win is None:
        tops += [t for t in app.topLevelWidgets() if t is not win]
    for w in tops:                              # pools and pages first, every window, before anything is deleted
        if not isValid(w):
            continue
        for name in ("teardown", "shutdown"):
            fn = getattr(w, name, None)
            if callable(fn):
                fn()
                break
    for w in tops:
        if isValid(w):
            close_plots(w)
    n = 0
    for w in tops:
        if isValid(w):
            w.deleteLater()
            n += 1
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if everything or win is None:
        # 1.9: any background job thread still running (a window closed without its teardown, a card's estimate) is
        # cancelled and waited for, bounded; what still runs after the wait is named in the log
        from .tasks import join_workers
        join_workers()
    return n


if __name__ == "__main__":                                       # pragma: no cover
    sys.exit(main())
