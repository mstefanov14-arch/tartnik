"""
v1.2 item 8 (Mike 2026-11-05 02:40 / 02:54) — the finished look: Tartnik as the display name and the .exe title only,
Mike's logo as the icon, and no leftover decision text in the app.

* No user-facing string in `ajslice/gui` (labels, captions, tooltips, help) carries a person's name, a date, a decision
  ID, a builder label, a plan item or an old version tag; visible text says "(est.)" for our own estimates — "(ours)"
  stays in written files (headers, run sheets, reports) and in tooltips.
* The window, About and the help window say Tartnik; the package, the CLI, the settings folder and .ajslice files keep
  the name ajslice.
* The icon files load; the Windows launcher is Tartnik.exe with the icon and a version resource; the installer is
  Tartnik_setup_<version>.exe and still upgrades the 1.1 install (same folder and registry keys).
"""
from __future__ import annotations

import ast
import importlib.util
import os
import re
from pathlib import Path

import pytest

GUI = Path(__file__).resolve().parents[1] / "gui"
REPO = Path(__file__).resolve().parents[2]
WIN = REPO / "packaging" / "windows"

#: files that hold no user-facing text (demos, dev tools, the shell / workspace contract, the stylesheet) or write
#: files (report.py: the HTML report keeps "(ours)" like every other written file)
SKIP = {"demo.py", "demo_g4.py", "view_demo.py", "contracts.py", "__init__.py", "__main__.py",
        "report.py", "style.py"}
STRICT = re.compile(r"\bMike\b|\b20\d\d-\d\d-\d\d\b|\bD-\d{3}\b|\bbuilder [A-Z]\w*\b|\bQA ?m\d+|\bG\d\b|\bv0\.\d+\b"
                    r"|\bv1\.[01](\.\d)?\b|\bitem \d+\b|\bPLAN\b")
# v1.3 (item 3, 2026-11-07): every form of the mark — "(ours, …)" and "(…, ours)" too. Was: r"\(ours\)|\bare ours\b"
OURS = re.compile(r"\(ours\)|\bare ours\b|\(ours,|[,;] ours\)")
#: (file, start of the string): text written to a file, not shown — keeps the files' "(ours)" convention
WRITTEN = {("calib_page.py", "ajslice desktop app — Calibrate from images")}
#: (file, exact string): the "(ours)" → "(est.)" translation table itself (adapters.ui_marks), never shown
MARK_TABLE = {("adapters.py", "(ours)"), ("adapters.py", " (ours)"),
              # v1.3 (item 3, 2026-11-07): the translation table grew the "(est., ours)" forms
              ("adapters.py", "(est., ours)"), ("adapters.py", "est., ours)")}
LOGF = {"debug", "info", "warning", "error", "exception", "getLogger", "critical"}
TIPF = {"setToolTip", "setStatusTip", "setWhatsThis"}
TIPK = ("tooltip", "tip", "tool_tip", "help_text", "detail", "why")


def _strings(path: Path):
    """(lineno, text, is_tooltip) for every string constant in `path` that can reach the user: not a docstring, not
    a log message, not an exception's own text."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    internal, tip = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            internal.add(id(n.body[0].value))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            tgt = internal if n.func.attr in LOGF else tip if n.func.attr in TIPF else None
            if tgt is not None:
                tgt.update(id(a) for a in ast.walk(n) if isinstance(a, ast.Constant))
        if isinstance(n, ast.Raise):
            internal.update(id(a) for a in ast.walk(n) if isinstance(a, ast.Constant))
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg in TIPK:
                    tip.update(id(a) for a in ast.walk(kw.value) if isinstance(a, ast.Constant))
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in internal:
            yield n.lineno, n.value, id(n) in tip


def _gui_files():
    return [f for f in sorted(GUI.glob("*.py")) if f.name not in SKIP]


def test_no_decision_leftovers_in_gui_text():
    """Names, dates, decision IDs, builder labels, plan items and old version tags: none, tooltips included."""
    hits = [f"{f.name}:{ln}: {STRICT.search(s).group(0)!r} in {s[:90]!r}"
            for f in _gui_files() for ln, s, _ in _strings(f) if STRICT.search(s)]
    assert not hits, "\n".join(hits)


def test_visible_estimates_say_est_not_ours():
    # v1.3 (item 3, 2026-11-07): tooltips included — nothing the app shows says "(ours)" (maintainer 01:43, H3).
    # Was: `if not is_tip and OURS.search(s) …` (1.2 let tooltips keep "(ours)")
    hits = [f"{f.name}:{ln}: {s[:90]!r}" for f in _gui_files() for ln, s, is_tip in _strings(f)
            if OURS.search(s) and not any(f.name == w and s.startswith(p) for w, p in WRITTEN)
            and (f.name, s) not in MARK_TABLE]
    assert not hits, "\n".join(hits)


def test_the_checker_catches_a_leftover(tmp_path):
    """The scan itself: a planted label, tooltip and docstring — only the first two are flagged."""
    f = tmp_path / "planted.py"
    f.write_text('"""Mike 2026-11-05: docstrings are developer notes."""\n'
                 'def page(w):\n'
                 '    w.setToolTip("frozen (D-022)")\n'
                 '    return label("Size (Mike, 2026-10-31) 12 µm (ours)")\n', encoding="utf-8")
    got = [(ln, bool(STRICT.search(s)), bool(OURS.search(s)), tip) for ln, s, tip in _strings(f)]
    assert (3, True, False, True) in got and (4, True, True, False) in got
    assert not any(ln == 1 for ln, *_ in got)


def test_display_name_and_icons():
    from ajslice import appinfo
    assert appinfo.APP_DISPLAY_NAME == "Tartnik"
    assert all(p.is_file() and p.stat().st_size > 1000 for p in appinfo.APP_ICONS)
    assert appinfo.notices_text([], title="").startswith("Tartnik ")


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_window_about_and_icon(qapp):
    from ajslice.gui import app as A
    from ajslice.gui.window import MainWindow
    A._brand(qapp)
    assert not qapp.windowIcon().isNull() and 256 in [s.width() for s in qapp.windowIcon().availableSizes()]
    w = MainWindow(theme="light")
    try:
        assert w.windowTitle() == "Tartnik" and w.a_about.text() == "About Tartnik"
        assert w.header.word.text() == "Tartnik"                           # the header's wordmark
        assert w.header.mark.pixmap() is not None and not w.header.mark.pixmap().isNull()
        assert "ajslice" not in w.windowTitle()
    finally:
        w.close()
    from ajslice.gui import about
    assert about.version_block().startswith("Tartnik ") and "(ajslice)" in about.version_block().splitlines()[0]


def _bundle_module():
    spec = importlib.util.spec_from_file_location("ajslice_bwb_test", WIN / "build_windows_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_settings_keep_the_package_name():
    """applicationName stays "ajslice" (QSettings / AppData folders: the 1.1 settings are found again)."""
    src = (GUI / "app.py").read_text(encoding="utf-8")
    assert 'QCoreApplication.setApplicationName("ajslice")' in src and "setApplicationDisplayName(" not in src


def test_windows_launcher_and_installer_names():
    m = _bundle_module()
    assert (m.APP_EXE, m.CLI_EXE, m.APP_DISPLAY_NAME) == ("Tartnik.exe", "ajslice-cli.exe", "Tartnik")
    assert m.ICON.is_file()
    rc = m.launcher_rc("Tartnik", "Tartnik.exe", "1.2.0")
    assert '1 ICON "tartnik.ico"' in rc and "FILEVERSION 1,2,0,0" in rc and 'VALUE "FileDescription", "Tartnik"' in rc
    nsi = (WIN / "installer.nsi").read_text(encoding="utf-8")
    assert '!define APPNAME "Tartnik"' in nsi and '!define APP_EXE "Tartnik.exe"' in nsi
    assert '"Tartnik_setup_${VERSION}.exe"' in nsi and "MUI_ICON" in nsi
    # an upgrade over 1.1: same folder, same uninstall / app keys, the old launcher and Start-menu entries removed
    assert 'InstallDir "$LOCALAPPDATA\\Programs\\ajslice"' in nsi
    assert 'Uninstall\\ajslice"' in nsi and '!define APP_KEY "Software\\ajslice"' in nsi
    assert 'Delete "$INSTDIR\\ajslice.exe"' in nsi and 'RMDir "$SMPROGRAMS\\ajslice"' in nsi
    c = (WIN / "launcher.c").read_text(encoding="utf-8")
    assert '#define AJ_TITLE L"Tartnik"' in c and 'L"ajslice"' not in c
