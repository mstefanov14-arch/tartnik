"""
ajslice.gui.window — the main window and the workflows (v0.8; docs/GUI.md).

Header (identity, source switcher, file actions, preset, confirm indicator, job chip, panel / theme toggles, menu) ·
settings (left) · the workspace (through `contracts.WorkspaceAPI` only) or the library page (centre) ·
the inspector (right) · the status bar.  The window owns the state: the loaded model, the current plan, the job; it
calls the existing package for everything it shows (`ajslice.services.helpers` as H, `ajslice.services.jobs` as J, the
generators, calibration, library) and never re-implements a rule, a count or a time.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QByteArray, QEvent, QSettings, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu,
                               QProgressBar, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from ..appinfo import APP_DISPLAY_NAME as APP_TITLE         # v1.2: "Tartnik" in titles
from ..services import helpers as H
from . import adapters as A
from . import contracts as C
from . import icons as I
from . import style as S
from . import tokens as T
from .g4_bridge import V11G4Mixin, _G4CloseWatch
from .ink_controller import InkViewMixin                # 1.9 (C2 / C3): the inks in the main views, Split here
from .inspector import Inspector, OpenCard
from .library import LibraryPage, SaveSheet, default_library_root
from .material_panel import MaterialMixin              # 1.9 (C4): the material map, its panel and the body pick
from .menu_actions import V11PMixin
from .param_controller import ParamControllerMixin
from .param_panel import StructureCard, generate
from .project import ProjectMixin                     # v1.1 Phase 3 (G3): projects, recovery, undo / redo, diagnostics
from .settings import SettingsPanel
from .save_mixin import SaveMixin                    # 1.9: saving a file and saving to the library
from .echem_inputs_mixin import EchemInputsMixin      # 1.9 (E5, E5b): the Echem tab's inputs, undo and project
from .settings_nav import SettingsNavMixin
from .sheets import AboutSheet, ShortcutsSheet
from .slice_controller import PlanState, SliceControllerMixin, plain
from .stl_panel import UNSAVED_TEXT, ModelSizeCard, ModelState, load_model
from .tasks import Background
from .widgets import Banner, IconButton, SegmentedControl, TagLabel, ToastHost, label, set_prop, vsep

from .settings_org import APP, ORG, user_settings     # 1.9: the settings organisation, and the one-time carry-over
#: the core modules `H` imports lazily inside its functions: imported once on the main thread before any background
#: task, so two worker threads never import the same module at once (Python's import lock then raises _DeadlockError)
PREIMPORT = ("ajslice.pipeline", "ajslice.io.stl", "ajslice.slicer.overhang", "ajslice.slicer.scale",
             "ajslice.slicer.slice", "ajslice.explain", "ajslice.preview.frames", "ajslice.preview.explain_view",
             "ajslice.preview.buildup", "ajslice.lisp.emit", "ajslice.lisp.bands", "ajslice.lisp.dxf",
             "ajslice.lisp.order", "ajslice.calibration", "ajslice.generators", "ajslice.library", "ajslice.sizing",
             "ajslice.rules.constraints")


_OPT_MISSING: dict = {}


def optimizer_available() -> tuple[bool, str]:
    """(True, "") when `ajslice.optimize.candidates.optimize` exists in this build, else (False, why).
    A module that is not there is looked for once per process (the header asks often)."""
    import importlib
    import sys
    name = "ajslice.optimize.candidates"
    if name not in sys.modules and "why" in _OPT_MISSING:
        return False, _OPT_MISSING["why"]
    try:
        _c = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        _OPT_MISSING["why"] = f"The optimizer is not in this build (ajslice.optimize.candidates missing: {exc.name})."
        return False, _OPT_MISSING["why"]
    except Exception as exc:                          # a broken module: said, never raised
        return False, f"The optimizer could not load ({exc.__class__.__name__}: {exc})."
    if not callable(getattr(_c, "optimize", None)):
        return False, "The optimizer is not in this build (no candidates.optimize)."
    return True, ""


def preimport() -> list[str]:
    """Import PREIMPORT on the calling (main) thread; returns the modules that failed (logged, never raised)."""
    import importlib
    import logging
    bad = []
    for m in PREIMPORT:
        try:
            importlib.import_module(m)
        except Exception as exc:                        # a module missing in a build: the feature says so later
            logging.getLogger("ajslice.gui").warning("pre-import of %s failed: %s", m, exc)
            bad.append(m)
    return bad
MESH_FILTER = "Meshes (*.stl *.obj *.ply *.off);;All files (*)"      # v1.6: 3MF is not offered
#: v1.6: what opening a 3MF says — no reader is shipped for it
NO_3MF_TEXT = "3MF is not supported yet: export an STL"
JOB_POLL_MS = 100
#: v1.1 fix round (F2): during Watch it print the inspector's layer panel updates at most this often (ms) — it follows
#: the playback and stays cheap (one panel rebuild per interval, whatever the speed) [ASSUMED]
LAYER_FOLLOW_PLAY_MS = 120
#: below this window width the settings panel starts collapsed unless the user set it
NARROW_W = 1400
log = logging.getLogger("ajslice.gui")
NO_INK = "Ink: none"                    # v1.4 (R27): the header chip says what it is
WS_VERBS = {"show_plan": "show this plan", "show_model": "show the model", "clear_plan": "clear the plan",
            "show_empty": "show the empty state", "set_layer": "go to that layer", "set_busy": "update its overlay",
            "set_theme": "switch the theme", "set_mode": "switch the view"}


def make_workspace(cls, *, persist: bool, theme: str):
    """`cls(persist=…, theme=…)` when the class takes them (the real Workspace), else `cls()`."""
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        params = {}
    kw = {k: v for k, v in (("persist", persist), ("theme", theme)) if k in params}
    return cls(**kw)


# --------------------------------------------------------------------------- #
# the workspace class — fails loudly when it is missing
# --------------------------------------------------------------------------- #
def workspace_class():
    """`ajslice.gui.workspace.Workspace`."""
    if importlib.util.find_spec("ajslice.gui.workspace") is not None:
        from .workspace import Workspace
        return Workspace
    raise RuntimeError("ajslice.gui.workspace (the central workspace) is missing from this build — "
                       "the desktop app cannot start without it.")


# --------------------------------------------------------------------------- #
# per-user conveniences (QSettings)
# --------------------------------------------------------------------------- #
class Prefs:
    """The user's conveniences.  `temporary` (default: True when a QSettings is given — screenshots, tests) means
    nothing here belongs to the user: the workspace then keeps its own options in memory only (persist=False)."""

    def __init__(self, settings: Optional[QSettings] = None, *, temporary: Optional[bool] = None) -> None:
        self.s = settings if settings is not None else user_settings()
        self.temporary = (settings is not None) if temporary is None else bool(temporary)

    def get(self, key: str, default=None):
        v = self.s.value(key, default)
        return default if v is None else v

    def set(self, key: str, value) -> None:
        self.s.setValue(key, value)

    def theme(self) -> Optional[str]:
        t = self.get("ui/theme")
        return t if t in T.THEMES else None

    def recent(self) -> list[str]:
        try:
            v = json.loads(self.get("files/recent", "[]") or "[]")
            return [str(x) for x in v][:8]
        except Exception:
            return []

    def add_recent(self, path: str) -> None:
        r = [str(path)] + [p for p in self.recent() if p != str(path)]
        self.set("files/recent", json.dumps(r[:8]))

    def clear_recent(self) -> None:
        self.set("files/recent", "[]")

    def last_dir(self, kind: str) -> Path:
        d = self.get(f"dirs/{kind}") or self.get("dirs/any")
        p = Path(str(d)) if d else Path.home()
        return p if p.is_dir() else Path.home()

    def set_last_dir(self, kind: str, folder: Path) -> None:
        self.set(f"dirs/{kind}", str(folder))
        self.set("dirs/any", str(folder))

    def sync(self) -> None:
        self.s.sync()


class Dialogs:
    """Native dialogs (tests replace these methods with stubs)."""

    def __init__(self, parent: QWidget) -> None:
        self.parent = parent

    def open_path(self, title: str, start: str, filt: str) -> Optional[str]:
        p, _ = QFileDialog.getOpenFileName(self.parent, title, start, filt)
        return p or None

    def open_paths(self, title: str, start: str, filt: str) -> list:
        """Several files (v1.1 G2: the images of Calibrate from images)."""
        ps, _ = QFileDialog.getOpenFileNames(self.parent, title, start, filt)
        return list(ps or [])

    def save_path(self, title: str, start: str, filt: str) -> Optional[str]:
        p, _ = QFileDialog.getSaveFileName(self.parent, title, start, filt)
        return p or None

    def folder(self, title: str, start: str) -> Optional[str]:
        p = QFileDialog.getExistingDirectory(self.parent, title, start)
        return p or None

    def ask(self, title: str, text: str, choices) -> Optional[str]:
        """A question with named answers [(key, button text), …] — the key of the one clicked (the last = Cancel /
        Esc)."""
        from PySide6.QtWidgets import QMessageBox
        from .widgets import set_box_text
        box = QMessageBox(self.parent)
        box.setWindowTitle(title)
        set_box_text(box, text)                        # v1.3: the question in one line, the rest Details
        box.setIcon(QMessageBox.Icon.Question)
        roles = {"export": QMessageBox.ButtonRole.AcceptRole, "discard": QMessageBox.ButtonRole.DestructiveRole,
                 "cancel": QMessageBox.ButtonRole.RejectRole}
        btns = {}
        for key, txt in choices:
            btns[box.addButton(txt, roles.get(key, QMessageBox.ButtonRole.ActionRole))] = key
        if choices:
            box.setEscapeButton(next(b for b, k in btns.items() if k == choices[-1][0]))
        box.exec()
        return btns.get(box.clickedButton(), choices[-1][0] if choices else None)

    def reveal(self, path: Path) -> None:
        p = Path(path)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p if p.is_dir() else p.parent)))


# --------------------------------------------------------------------------- #
# header and status bar
# --------------------------------------------------------------------------- #
def _logo_pixmap(size: int, dpr: float = 1.0):
    """The Tartnik logo at `size` logical px (the .ico's own small sizes use the head crop), or None."""
    try:
        from PySide6.QtGui import QIcon
        from ..appinfo import APP_ICONS
        f = next((p for p in APP_ICONS if p.is_file()), None)
        if f is None:
            return None
        pm = QIcon(str(f)).pixmap(int(round(size * max(dpr, 1.0))))
        if pm.isNull():
            return None
        pm.setDevicePixelRatio(max(dpr, 1.0))
        return pm
    except Exception:
        return None


class Header(QFrame):
    #: the logo or the wordmark was clicked: the Settings navigator opens
    settingsRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "header")
        self.setFixedHeight(T.SIZE["header_h"])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 10, 0)
        lay.setSpacing(6)
        self.mark = QLabel()
        lay.addWidget(self.mark)
        self.word = label(APP_TITLE, "wordmark")
        lay.addWidget(self.word)
        for w in (self.mark, self.word):        # the logo and the wordmark open Settings, as in other programs
            w.setCursor(Qt.CursorShape.PointingHandCursor)
            w.setToolTip("Settings: every setting in one place (Ctrl+,)")
            w.installEventFilter(self)
        lay.addSpacing(10)
        lay.addWidget(vsep(self))
        lay.addSpacing(6)
        self.source = SegmentedControl([("stl", "Slice STL", "box", "Slice an STL (Ctrl+1)"),
                                        ("param", "Parametric", "grid-3x3",
                                         "Pads, wavy walls, pillar grids, the calibration coupon (Ctrl+2)"),
                                        ("lib", "Library", "library", "Browse and save frozen versions (Ctrl+3)")])
        lay.addWidget(self.source)
        lay.addSpacing(6)
        lay.addWidget(vsep(self))
        lay.addSpacing(2)
        self.open_btn = IconButton("folder-open", "Open a model (Ctrl+O) — the arrow lists recent files", role="header",
                                   text="Open")
        self.open_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.recent_menu = QMenu(self.open_btn)
        self.open_btn.setMenu(self.recent_menu)
        self.export_btn = IconButton("download", "Export… (Ctrl+E)", role="header", text="Export")
        self.save_btn = IconButton("archive", "Save to library… (Ctrl+Shift+S)", role="header", text="Save to library")
        self.tools_btn = IconButton("settings-2", "Tools and utilities", role="header", text="Tools")
        self.tools_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.tools_menu = QMenu(self.tools_btn)
        self.tools_menu.setToolTipsVisible(True)
        self.tools_btn.setMenu(self.tools_menu)
        for b in (self.open_btn, self.export_btn, self.save_btn, self.tools_btn):
            lay.addWidget(b)
        lay.addStretch(1)
        self.preset_btn = IconButton("printer", "Machine / nozzle preset", role="header", text="—")
        self.preset_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.preset_menu = QMenu(self.preset_btn)
        self.preset_btn.setMenu(self.preset_menu)
        lay.addWidget(self.preset_btn)
        self.preset_tag = TagLabel("measured", "measured", "This preset was fitted from a calibration coupon")
        lay.addWidget(self.preset_tag)
        lay.addSpacing(4)
        self.confirm_chip = IconButton("triangle-alert", "", role="chip", text="", size=14)
        lay.addWidget(self.confirm_chip)
        self.job_chip = IconButton("circle-dot", "Job state", role="chip", text="Idle", size=14)
        lay.addWidget(self.job_chip)
        lay.addSpacing(4)
        lay.addWidget(vsep(self))
        self.left_btn = IconButton("panel-left", "Settings panel (Ctrl+[)", checkable=True, size=17)
        self.right_btn = IconButton("panel-right", "Inspector (Ctrl+])", checkable=True, size=17)
        self.theme_btn = IconButton("sun", "Light theme (Ctrl+Shift+L)", size=17)
        self.menu_btn = IconButton("list", "Menu", size=17)
        self.menu_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        for b in (self.left_btn, self.right_btn, self.theme_btn, self.menu_btn):
            b.setFixedSize(30, 30)
            lay.addWidget(b)
        self._compact = None
        self.retheme(S.current_theme())

    def eventFilter(self, obj, ev) -> bool:                 # noqa: N802 — Qt's name
        if obj in (self.mark, self.word) and ev.type() == QEvent.Type.MouseButtonRelease and \
                ev.button() == Qt.MouseButton.LeftButton:
            self.settingsRequested.emit()
            return True
        return super().eventFilter(obj, ev)

    def set_compact(self, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        st = Qt.ToolButtonStyle.ToolButtonIconOnly if compact else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        for b in (self.open_btn, self.export_btn, self.save_btn, self.tools_btn):
            b.setToolButtonStyle(st)

    def set_chip(self, chip: IconButton, sev: str, text: str, icon_name: Optional[str] = None, tip: str = "") -> None:
        parts = T.status_parts(sev, S.current_theme())
        set_prop(chip, "status", sev)
        chip.set_icon(icon_name or parts["icon"], color=parts["text"])
        chip.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        chip.setText(text)
        chip.setToolTip(tip)

    def retheme(self, theme: str) -> None:
        p = T.palette(theme)
        logo = _logo_pixmap(22, self.devicePixelRatioF())          # v1.2: the logo, else the glyph
        self.mark.setPixmap(logo if logo is not None else I.pixmap("layers-3", 20, p["accent"]))
        self.theme_btn.set_icon("sun" if theme == "dark" else "moon")
        self.theme_btn.setToolTip(("Light" if theme == "dark" else "Dark") + " theme (Ctrl+Shift+L)")


class StatusBar(QFrame):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "statusbar")
        self.setFixedHeight(T.SIZE["statusbar_h"])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 10, 0)
        lay.setSpacing(2)
        self.counts: dict[str, IconButton] = {}
        for sev in ("fail", "warn", "ok"):
            parts = T.status_parts(sev, S.current_theme())
            b = IconButton(parts["icon"], f"Go to the first {sev.upper()} layer", role="sb", text=f"– {sev}", size=13)
            b.set_icon(parts["icon"], color=parts["text"])  # v1.6 (G9): the text colour (≥ 4.5 : 1), not the fill
            self.counts[sev] = b
            lay.addWidget(b)
        self.seps = []

        def sep():
            s = vsep(self, 14)
            self.seps.append(s)
            lay.addSpacing(4)
            lay.addWidget(s)
            lay.addSpacing(4)
            return s
        self._s1 = sep()
        self.features = label("", "sb")
        lay.addWidget(self.features)
        self._s2 = sep()
        self.time = label("", "sb")
        lay.addWidget(self.time)
        self._s3 = sep()
        self.extents = label("", "sb")
        self.extents.setToolTip("Model extents (X × Y × Z) at the current size")
        lay.addWidget(self.extents)
        self._s4 = sep()
        self.preset = label("", "sb-muted")
        lay.addWidget(self.preset)
        lay.addStretch(1)
        self.model = label("no model", "sb-muted")
        self.model.setProperty("uiText", "user")       # v1.3 fix round (2026-11-07): the model's / design's own name
        lay.addWidget(self.model)
        sep()
        self.job = label("idle", "sb-muted")
        lay.addWidget(self.job)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(120)
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.hide()
        lay.addSpacing(6)
        lay.addWidget(self.bar)

    def set_counts(self, counts: Optional[dict]) -> None:
        for sev, b in self.counts.items():
            b.setVisible(counts is not None)
            if counts is not None:
                n = int(counts.get(sev, 0))
                b.setText(f"{n:,} {sev}")
                b.setEnabled(n > 0)
                b.setToolTip(f"{n:,} {sev.upper()} layer(s)" + (" — click: the first one" if n else ""))
        self._s1.setVisible(counts is not None)

    def set_items(self, features: Optional[str], time: Optional[str], extents: Optional[str], preset: str,
                  model: str) -> None:
        for lbl, v, s in ((self.features, features, self._s2), (self.time, time, self._s3),
                          (self.extents, extents, self._s4)):
            lbl.setText(v or "")
            lbl.setVisible(bool(v))
        self._s2.setVisible(bool(features))
        self._s3.setVisible(bool(time))
        self._s4.setVisible(bool(extents))
        self.preset.setText(preset)
        self.model.setText(model)

    def retheme(self, theme: str) -> None:
        for sev, b in self.counts.items():
            parts = T.status_parts(sev, theme)
            b.set_icon(parts["icon"], color=parts["text"])  # v1.6 (G9)


# --------------------------------------------------------------------------- #
# the window
# --------------------------------------------------------------------------- #
class MainWindow(InkViewMixin, SliceControllerMixin, ParamControllerMixin, V11PMixin, V11G4Mixin, ProjectMixin,
                 SettingsNavMixin, MaterialMixin, SaveMixin, EchemInputsMixin, QMainWindow):
    def __init__(self, *, theme: Optional[str] = None, library: Optional[str] = None, prefs: Optional[Prefs] = None,
                 workspace_factory: Optional[Callable[[], QWidget]] = None) -> None:
        super().__init__()
        self.prefs = prefs or Prefs()
        self.theme = theme or self.prefs.theme() or T.DEFAULT_THEME
        app = QApplication.instance()
        S.apply(app, self.theme)
        preimport()
        self.dialogs = Dialogs(self)
        self.bg = Background(self)
        self.model: Optional[ModelState] = None
        self.ps: Optional[PlanState] = None
        self.job: Optional[J.SliceJob] = None
        self.last_job: Optional[dict] = None
        self.est: Optional[dict] = None
        self.est_key = None
        self._est_cache: dict = {}
        self._sug_cache: dict = {}
        self._ov_key = None
        self._confirmed_keys: set = set()
        self._auto_slice = False
        self._pending_req: Optional[dict] = None
        self._job_msg: Optional[tuple[str, str]] = None
        self._ws_has_plan = False
        self._plans: dict[str, Optional[PlanState]] = {"stl": None, "param": None}   # per source
        self._view = "stl"                      # whose state the workspace / inspector show ("stl" | "param")
        self._ws_errors: set = set()
        self._export_sheet = None
        self._export_sheets: dict = {}          # one per source, deleted when its plan is replaced
        self._left_user = None                  # the settings panel as the user set it (None = follow the width)
        self._narrow = None
        self._save_sheet = None
        self._shortcuts_sheet = None
        self._about_sheet = None
        self._palette_sheet = None
        self._multi_sheet = None
        self._thumb_seq = None
        self._thumb_png: Optional[bytes] = None
        self.source = "stl"
        self.setWindowTitle(APP_TITLE)
        self.setMinimumSize(T.SIZE["min_window_w"], T.SIZE["min_window_h"])

        if workspace_factory is not None:
            self.ws = workspace_factory()
        else:                                   # a temporary Prefs → the workspace keeps no options
            self.ws = make_workspace(workspace_class(), persist=not self.prefs.temporary, theme=self.theme)
        missing = C.check_workspace(self.ws)
        if missing:
            raise RuntimeError(f"the workspace does not meet contracts.WorkspaceAPI: missing {', '.join(missing)}")
        self._build_ui(library)
        self._build_actions()
        self._connect()
        self._restore()
        self.ws.set_theme(self.theme)
        self.ws.show_empty()
        self.set_source("stl")
        self._init_v11_g4()                     # v1.1 G4: presets & inks, report, help, print records (block below)
        self._settings_changed()
        self._refresh_all()
        self._init_v11_p()                      # v1.1 P: Batch…, What's new, Settings › App update check (block below)
        self._g3_init()                         # v1.1 Phase 3 (G3, gui/project.py): projects, undo / redo, recovery
        self._c4_init()                         # 1.9 (C4, gui/material_panel.py): the material map (after undo)
        self._v13_echem_init()                  # v1.3: the Echem tab (block below)
        self._ink_init()                        # 1.9 (C2 / C3): the inks in the main views, Split here (ink_controller)

    # ------------------------------------------------------------------ UI
    def _build_ui(self, library: Optional[str]) -> None:
        root = QWidget()
        root.setObjectName("AppRoot")
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.header = Header(root)
        v.addWidget(self.header)
        self.preset_error = Banner("fail", "")
        err = A.preset_error_line()
        self.preset_error.setVisible(bool(err))
        if err:
            self.preset_error.set("fail", A.esc(err))
        v.addWidget(self.preset_error)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(1)
        nozzle = self.prefs.get("settings/nozzle")
        opts = H.nozzle_options() if not err else []
        nz = next((n for n in opts if str(n) == str(nozzle)), None)
        self.settings = SettingsPanel(nozzle=nz)
        self.settings.setMinimumWidth(T.SIZE["left_min"])
        self.settings.setMaximumWidth(T.SIZE["left_max"])
        self.split.addWidget(self.settings)
        self.center = QStackedWidget()
        host = QFrame()
        host.setProperty("role", "workspace-host")
        hl = QVBoxLayout(host)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(self.ws)
        self.center.addWidget(host)
        self.library = LibraryPage(save_copy=self._lib_save_copy, show_folder=self.dialogs.reveal,
                                   pick_folder=self._pick_folder)
        lib_root = library or self.prefs.get("library/root") or str(default_library_root())
        if library or os.environ.get("AJSLICE_LIBRARY"):
            lib_root = library or os.environ.get("AJSLICE_LIBRARY")
        self.library.root.setText(str(lib_root))
        self.library.save_form.set_root(self.library.root_path())
        self.center.addWidget(self.library)
        self.center.setMinimumWidth(480)
        self.split.addWidget(self.center)
        self.inspector = Inspector()
        self.inspector.setMinimumWidth(T.SIZE["right_min"])
        self.inspector.setMaximumWidth(T.SIZE["right_max"])
        self.split.addWidget(self.inspector)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setStretchFactor(2, 0)
        v.addWidget(self.split, 1)
        self.statusbar_w = StatusBar(root)
        v.addWidget(self.statusbar_w)
        self.toasts = ToastHost(root, region=self._toast_region, watch=(self.center, self.inspector, self.settings))
        # setup cards in the inspector
        self.open_card = OpenCard()
        self.model_card = ModelSizeCard()
        self.struct_card = StructureCard(save=self.save_bytes, open_file=self._open_file, toast=self.toast)
        self.lib_card = QWidget()
        self.inspector.setup_stack.addWidget(self.open_card)
        self.inspector.setup_stack.addWidget(self.model_card)
        self.inspector.setup_stack.addWidget(self.struct_card)
        self.inspector.setup_stack.addWidget(self.lib_card)
        # menu
        self._build_menu()
        self._fill_presets()
        self._build_opt_banner()

    def _build_menu(self) -> None:
        m = QMenu(self)
        self.menu = m
        self.header.menu_btn.setMenu(m)

    def _act(self, text: str, slot: Callable, keys=(), *, tip: str = "", checkable: bool = False,
             icon: Optional[str] = None) -> QAction:
        a = QAction(text, self)
        if keys:
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        a.setToolTip(tip or text)
        a.setCheckable(checkable)
        if icon:
            a.setIcon(I.icon(icon, "text_2", theme=self.theme))
        a.triggered.connect(slot)
        self.addAction(a)
        return a

    def _build_actions(self) -> None:
        self.a_new = self._act("New / Reset", self.reset, ["Ctrl+N"], tip="Clear the model (cancels a running slice)")
        self.a_open = self._act("Open model…", self.open_dialog, ["Ctrl+O"], icon="folder-open")
        self.a_primary = self._act("Slice / Generate", self.primary, ["Ctrl+Return", "Ctrl+Enter"])
        self.a_cancel = self._act("Cancel slicing", self.cancel_or_close, ["Esc"])
        self._set_cancel(False)
        self.a_export = self._act("Export…", self.open_export, ["Ctrl+E"], icon="download")
        self.a_save_lib = self._act("Save to library…", self.open_save_sheet, ["Ctrl+Shift+S"], icon="archive")
        self.a_search = self._act("Search the settings", self.focus_search, ["Ctrl+F"])
        self.a_settings = self._act("Settings…", lambda _=False: self.open_settings_nav(), ["Ctrl+,"],
                                    icon="settings-2", tip="Every setting in one place (Ctrl+,) — the logo opens it too")
        self.a_src = [self._act(t, lambda _=False, k=k: self.set_source(k), [f"Ctrl+{i + 1}"])
                      for i, (k, t) in enumerate((("stl", "Slice STL"), ("param", "Parametric"), ("lib", "Library")))]
        self.a_left = self._act("Settings panel", lambda on: self.set_panel("left", on, user=True), ["Ctrl+["],
                                checkable=True)
        self.a_right = self._act("Inspector", lambda on: self.set_panel("right", on, user=True), ["Ctrl+]"],
                                 checkable=True)
        self.a_theme = self._act("Dark theme", lambda _=False: self.toggle_theme(), ["Ctrl+Shift+L"], checkable=True)
        self.a_keys = self._act("Keyboard shortcuts", self.open_shortcuts, ["F1"])
        self.a_about = self._act(f"About {APP_TITLE}", self.open_about)
        self.a_quit = self._act("Quit", self.close, ["Ctrl+Q"])
        self.a_clear_recent = self._act("Clear recent files", self._clear_recent)
        # v1.0: the global Engineering detail switch (every Why dropdown open), remembered; the optimizer
        self.a_detail = self._act("Engineering detail", lambda on: self.set_engineering(on), ["Ctrl+Shift+D"],
                                  checkable=True, tip="Open every Why dropdown and detail group (remembered)")
        self.a_optimize = self._act("Optimize for AJ…", self.open_optimizer, ["Ctrl+Shift+O"], icon="scaling")
        self.a_calib_images = self._act("Calibrate from images…", lambda: self.open_calib_images(), icon="scan",
                                        tip="Photos of the printed coupon → its filled measurement sheet")
        self.a_multi = self._act("Multi-material…", self.open_multi, ["Ctrl+Shift+M"], icon="layers-2",
                                 tip="Slice one STL with multiple inks by height or by body (Ctrl+Shift+M)")
        self.a_multi_cli = self.a_multi
        self.a_palette = self._act("Command palette…", self.open_palette, ["Ctrl+K"], icon="search",
                                   tip="Search and run any command (Ctrl+K)")
        m = self.menu
        m.setToolTipsVisible(True)              # a disabled item says why
        m.addAction(self.a_new)
        m.addAction(self.a_open)
        self.recent_sub = m.addMenu("Recent files")
        m.addAction(self.a_export)
        m.addAction(self.a_save_lib)
        m.addSeparator()
        m.addAction(self.a_cancel)              # enabled only while a slice runs
        m.addAction(self.a_optimize)
        m.addAction(self.a_calib_images)
        m.addSeparator()
        m.addAction(self.a_settings)
        m.addAction(self.a_detail)
        m.addAction(self.a_left)
        m.addAction(self.a_right)
        m.addAction(self.a_theme)
        m.addSeparator()
        m.addAction(self.a_palette)
        m.addAction(self.a_keys)
        m.addAction(self.a_about)
        m.addSeparator()
        m.addAction(self.a_quit)
        self._fill_tools_menu()

    def _fill_tools_menu(self) -> None:
        tm = self.header.tools_menu
        tm.clear()
        for a in (getattr(self, "a_optimize", None), getattr(self, "a_calib_images", None),
                  getattr(self, "a_batch", None), getattr(self, "a_compare_print", None)):
            if a is not None:
                tm.addAction(a)
        tm.addSeparator()
        for a in (getattr(self, "a_presets", None), getattr(self, "a_log", None),
                  getattr(self, "a_prints", None)):
            if a is not None:
                tm.addAction(a)
        if getattr(self, "a_multi", None) is not None:
            tm.addSeparator()
            tm.addAction(self.a_multi)

    def _connect(self) -> None:
        h = self.header
        h.source.changed.connect(self.set_source)
        h.open_btn.clicked.connect(self.open_dialog)
        h.export_btn.clicked.connect(self.open_export)
        h.save_btn.clicked.connect(self.open_save_sheet)
        h.confirm_chip.clicked.connect(self.review_values)
        h.job_chip.clicked.connect(lambda: (self.set_panel("right", True, user=False),
                                            self.inspector.tabs.setCurrentIndex(0)))
        h.left_btn.toggled.connect(lambda on: self.set_panel("left", on, user=True))
        h.right_btn.toggled.connect(lambda on: self.set_panel("right", on, user=True))
        h.theme_btn.clicked.connect(self.toggle_theme)
        h.settingsRequested.connect(lambda: self.open_settings_nav())
        self.settings.changed.connect(self._settings_changed)
        self.settings.presetChanged.connect(lambda _n: self._fill_presets())
        self.settings.inkChanged.connect(self._ink_changed)                 # v1.1 (G2): the areal loading
        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.setInterval(250)
        self._settings_timer.timeout.connect(self._inputs_changed)
        self._est_timer = QTimer(self)
        self._est_timer.setSingleShot(True)
        self._est_timer.setInterval(250)
        self._est_timer.timeout.connect(self._estimate)
        self._job_timer = QTimer(self)
        self._job_timer.setInterval(JOB_POLL_MS)
        self._job_timer.timeout.connect(self._poll_job)
        self._gen_timer = QTimer(self)                  # v1.1 (G2): the lattice Generate's elapsed time in the bar
        self._gen_timer.setInterval(500)
        self._gen_timer.timeout.connect(lambda: self._update_action() if self.bg.job("generate") is not None
                                        else self._gen_timer.stop())
        self._layer_timer = QTimer(self)
        self._layer_timer.setSingleShot(True)
        self._layer_timer.setInterval(40)
        self._layer_timer.timeout.connect(self._show_layer)
        # workspace
        self.ws.layerChanged.connect(self.f2_layer_changed)    # v1.1 fix round (F2): throttled, follows playback
        # v1.3 fix round (2026-11-07): in print mode the view's chip says the coverage — the pad card's hides
        pm = getattr(self.ws, "printModeChanged", None)   # (a stand-in workspace in a test may not have it)
        if pm is not None:
            pm.connect(self.struct_card.set_coverage_elsewhere)
        self.ws.openRequested.connect(self.open_dialog)
        self.ws.fileDropped.connect(self._dropped)
        self.ws.parametricRequested.connect(self._parametric_requested)
        self.ws.viewSaved.connect(self._view_saved)
        # inspector
        ins = self.inspector
        ins.layerRequested.connect(self.go_layer)
        ins.action.primaryClicked.connect(self.primary)
        ins.action.secondaryClicked.connect(self.regenerate)                 # 1.9 (B7): Regenerate beside Export…
        ins.action.reviewValues.connect(self.review_values)
        ins.action.confirmToggled.connect(lambda on: on and self.settings.confirm.setChecked(True))   # v1.4 (R06)
        ins.action.progress.cancelRequested.connect(self.cancel_slice)
        ins.action.cancelRequested.connect(self.cancel_generate)              # v1.1 (G2): a lattice Generate
        ins.electrode.inkRequested.connect(self.focus_ink)
        ins.action.confirm.continueRequested.connect(self._confirm_continue)
        ins.action.confirm.suggestedRequested.connect(self._confirm_suggested)
        ins.action.confirm.cancelRequested.connect(self._confirm_cancel)
        ins.verdict.minSizeRequested.connect(self._slice_at_min)
        ins.verdict.chipRequested.connect(self._first_of)
        ins.verdict.optimizeRequested.connect(self.open_optimizer)
        ins.verdict.sliceAsIsRequested.connect(self.slice_as_is)
        self.open_card.openRequested.connect(self.open_dialog)
        self.open_card.recentRequested.connect(self.open_model)
        self.model_card.changed.connect(self._size_changed)
        self.model_card.surviveChanged.connect(lambda: self._settings_timer.start())
        self.struct_card.changed.connect(self._update_action)
        self.struct_card.presetRequested.connect(lambda n: self.settings.set_values({}, nozzle=n))   # v1.1 A2
        self.struct_card.layersChanged.connect(self.settings.set_passes)                          # v1.1 A5
        self.struct_card.imagesRequested.connect(self.open_calib_images)                           # v1.1 G2
        for sev, b in self.statusbar_w.counts.items():
            b.clicked.connect(lambda _=False, s=sev: self._first_of(s))
        # library
        self.library.save_form.saveRequested.connect(self.save_to_library)
        self.library.rootChanged.connect(lambda r: self.prefs.set("library/root", r))

    def _restore(self) -> None:
        g = self.prefs.get("window/geometry")
        if isinstance(g, (QByteArray, bytes)) and g:
            self.restoreGeometry(QByteArray(g))
        else:
            self.resize(1600, 960)
        sizes = self.prefs.get("window/split")
        try:
            sizes = [int(x) for x in json.loads(sizes)] if sizes else None
        except Exception:
            sizes = None
        self.split.setSizes(sizes if sizes and len(sizes) == 3 else [T.SIZE["left_w"], 1000, T.SIZE["right_w"]])
        try:
            self.settings.set_expanded_state(json.loads(self.prefs.get("settings/groups", "{}") or "{}"))
        except Exception:
            pass
        try:
            isz = json.loads(self.prefs.get("inspector/split", "null") or "null")
            self.inspector.split_sizes = [int(x) for x in isz] if isz and len(isz) == 2 else None
        except Exception:
            self.inspector.split_sizes = None
        lu = self.prefs.get("window/left_user")             # only an explicit toggle is remembered
        self._left_user = None if lu in (None, "") else str(lu) != "0"
        self.set_engineering(str(self.prefs.get("ui/engineering", "0")) == "1", save=False)
        right = str(self.prefs.get("window/right", "1")) != "0"
        self.set_panel("left", self._left_user if self._left_user is not None else self.width() >= NARROW_W,
                       user=False)
        self.set_panel("right", right, user=False)

    def save_prefs(self) -> None:
        self.prefs.set("window/geometry", self.saveGeometry())
        self.prefs.set("window/split", json.dumps(self.split.sizes()))
        self.prefs.set("ui/theme", self.theme)
        self.prefs.set("settings/nozzle", str(self.settings.nozzle()))
        self.prefs.set("settings/groups", json.dumps(self.settings.expanded_state()))
        if self._left_user is not None:
            self.prefs.set("window/left_user", "1" if self._left_user else "0")
        self.prefs.set("window/right", "1" if not self.inspector.isHidden() else "0")
        self.prefs.set("library/root", str(self.library.root_path()))
        if self.inspector.split_user and self.inspector.layer.isVisible():
            self.prefs.set("inspector/split", json.dumps(self.inspector.split.sizes()))
        self.prefs.sync()

    def closeEvent(self, ev) -> None:
        # v1.1 Phase 3 (G3): ONE question — an open project's Save / Discard / Cancel, with v1.1 A1's Export / Discard /
        # Cancel for an unsaved optimized design folded in (or that one alone without a project)
        if not self.g3_confirm_close("Closing Tartnik"):
            ev.ignore()
            return
        if self.job is not None and self.job.running:
            self.job.cancel()
        self.g3_closing()                       # v1.1 Phase 3 (G3): the optimizer worker ends, the recovery file goes
        self.save_prefs()
        self._job_timer.stop()
        self.teardown()                         # 1.9: the pools stop and the window waits for their work (bounded)
        super().closeEvent(ev)

    def teardown(self) -> None:
        """Take the window's insides down in an order Qt accepts, while the application lives: every background pool
        of its pages stops, then the workspace (its Echem page, its plots' scenes), then any other plot. No question
        is asked (the close asked it). Safe to call twice.

        1.9: every pool's jobs (a lattice Generate, the way-up check, …), the lattice card's estimate and a running
        slice are cancelled first, then ONE wait of at most `tasks.SHUTDOWN_WAIT_S` lets their threads end, so no
        worker of this window runs on into the interpreter's shutdown; what still runs after it is named in the log."""
        from shiboken6 import isValid
        if not isValid(self):
            return
        self._job_timer.stop()
        self.stop_work()
        ws_shutdown = getattr(self.ws, "shutdown", None)
        if callable(ws_shutdown):
            ws_shutdown()
        from .view2d import close_plots
        close_plots(self)

    def stop_work(self, wait_s: Optional[float] = None) -> list[str]:
        """1.9: cancel every background job of this window — each pool's jobs and queued calls, the lattice card's
        estimate, a running slice — then wait, at most `wait_s` (default `tasks.SHUTDOWN_WAIT_S`) in all, for their
        threads and the pools' running calls to end. Returns what still runs after the wait (named in the log)."""
        from . import tasks as TK
        stop_sens = getattr(getattr(self, "inspector", None), "stop_sensitivity", None)
        if callable(stop_sens):                 # its re-slices also hold a per-layer token of their own
            try:
                stop_sens()
            except Exception:                   # noqa: BLE001 — the close goes on
                log.debug("stopping the sensitivity re-slices at close", exc_info=True)
        pools = [self.bg] + self.findChildren(Background)
        for b in pools:
            if not b._closed:
                b.stop()
        threads, calls = [], []
        for b in pools:
            t, c = b.running_work()
            threads += t
            calls += c
        card = getattr(getattr(self, "struct_card", None), "lattice", None)
        th = card.stop_estimate() if callable(getattr(card, "stop_estimate", None)) else None
        if th is not None:
            threads.append(th)
        job = self.job
        if job is not None:
            if job.running:
                job.cancel()
            if getattr(job, "thread", None) is not None:
                threads.append(job.thread)
        threads = [t for t in threads if t.is_alive()]
        calls = [c for c in calls if not c.done()]
        if not threads and not calls:
            return []
        return TK.wait_threads(threads, calls, TK.SHUTDOWN_WAIT_S if wait_s is None else wait_s,
                               what="the window's background work")

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self.header.set_compact(self.width() < 1500)
        self.header.source.set_compact(self.width() < 1240)
        narrow = self.width() < NARROW_W
        if narrow != self._narrow:              # the settings panel follows the width until the user sets it
            self._narrow = narrow
            if self._left_user is None:
                self.set_panel("left", not narrow, user=False)

    # ------------------------------------------------------------------ chrome helpers
    def set_panel(self, which: str, on: bool, user: bool = True) -> None:
        """Show / hide a side panel.  `user` (the default: the header toggles, Ctrl+[ / Ctrl+], callers of this API)
        = the user's choice, remembered for the settings panel; the window's own width rule passes user=False."""
        w = self.settings if which == "left" else self.inspector
        if user and which == "left":
            self._left_user = bool(on)
        w.setVisible(bool(on))
        for b in ((self.header.left_btn, self.a_left) if which == "left" else (self.header.right_btn, self.a_right)):
            b.blockSignals(True)
            b.setChecked(bool(on))
            b.blockSignals(False)
        self.settings_nav_sync()                # the check marks were set with their signals blocked

    def toggle_theme(self) -> None:
        self.set_theme("light" if self.theme == "dark" else "dark")

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        S.apply(QApplication.instance(), theme)
        self.ws.set_theme(theme)
        for w in self.findChildren(QWidget):
            fn = getattr(w, "retheme", None)
            if callable(fn) and w is not self.ws:
                try:
                    fn(theme)
                except Exception:
                    pass
        self.header.retheme(theme)
        self.a_theme.blockSignals(True)
        self.a_theme.setChecked(theme == "dark")
        self.a_theme.blockSignals(False)
        self.prefs.set("ui/theme", theme)
        self._refresh_all()
        self.settings_nav_sync()

    def toast(self, sev: str, text: str, folder: Optional[Path] = None, timeout_ms: Optional[int] = None):
        action = ("Show in folder", lambda: self.dialogs.reveal(folder)) if folder else None
        return self.toasts.show_toast(sev, text, action=action, timeout_ms=timeout_ms)

    def _toast_region(self):
        """Toasts stack over the inspector column, above its action bar — never over the 3D view and its axes (v1.6)
        nor the action bar.  Without the inspector on screen: the workspace's bottom-right
        corner, above its navigator, as before."""
        from PySide6.QtCore import QPoint, QRect
        root = self.centralWidget()
        ins = self.inspector
        if ins.isVisible() and ins.width() >= 280:
            r = QRect(ins.mapTo(root, QPoint(0, 0)), ins.size())
            bar = ins.action
            if bar.isVisible():
                top = bar.mapTo(root, QPoint(0, 0)).y()
                if r.top() + 160 < top <= r.bottom():
                    r.setBottom(top - 1)
            return r
        r = QRect(self.center.mapTo(root, QPoint(0, 0)), self.center.size())
        nav = getattr(self.ws, "nav", None)
        if self.center.currentIndex() == 0 and nav is not None and nav.isVisible():
            top = nav.mapTo(root, QPoint(0, 0)).y()
            if r.top() + 160 < top < r.bottom():
                r.setBottom(top)
        return r

    def _parametric_requested(self) -> None:
        """The empty state's Generate: in Parametric it generates (round 2); elsewhere it opens Parametric."""
        if self.source == "param":
            self.generate()
        else:
            self.set_source("param")

    def _show_empty(self, kind: str = "stl") -> None:
        """The workspace's empty state for `kind` ("stl" | "param"); a workspace without the `kind` argument (before
        the round-2 contract) gets the plain call."""
        try:
            takes_kind = "kind" in inspect.signature(self.ws.show_empty).parameters
        except (TypeError, ValueError):
            takes_kind = False
        if takes_kind:
            self._ws("show_empty", kind)
        else:
            self._ws("show_empty")

    def _set_cancel(self, on: bool) -> None:
        """*Cancel slicing* (Esc, the menu): enabled only while a slice (or, v1.1 G2, a lattice Generate) runs, and says
        why when it is not."""
        gen = bool(on) and getattr(self, "bg", None) is not None and self.bg.job("generate") is not None
        self.a_cancel.setEnabled(bool(on))
        fn = getattr(self.ws, "set_escape_enabled", None)       # v1.1 A4: never two live Esc shortcuts
        if callable(fn):
            fn(not on)
        self.a_cancel.setText("Cancel generating" if gen else "Cancel slicing")
        self.a_cancel.setToolTip(("Cancel the running lattice Generate — nothing is made (Esc)" if gen else
                                  "Cancel the running slice — nothing is written (Esc)") if on else
                                 "No slice is running — Cancel slicing works while a slice runs (Esc)")

    def _view_saved(self, path: str) -> None:
        """The workspace wrote a file itself (Save view as PNG…): the same confirmation as every save."""
        p = Path(str(path))
        self.toast("ok", f"Saved {p.name}", folder=p)

    # ------------------------------------------------------------------ v1.3: the Echem tab
    def _v13_echem_init(self) -> None:
        """Settings › Ink › Show Echem tab → the workspace's Echem mode, remembered per user (Prefs "view/echem_tab");
        the lattice card's Battery check opens the tab with the card's design."""
        on = str(self.prefs.get("view/echem_tab", "false")).lower() in ("1", "true", "yes")
        self.settings.set_echem_tab(on, emit=False)
        self.settings.echemToggled.connect(self._v13_echem_toggled)
        self._echem_state: Optional[dict] = None          # 1.9 (E5): the tab's edits while its page is not made
        self.settings.inkChanged.connect(self._echem_feed_ink)
        if on and callable(getattr(self.ws, "set_echem_enabled", None)):
            self._ws("set_echem_enabled", True)
            self._echem_hook()
        lat = getattr(getattr(self, "struct_card", None), "lattice", None)
        if lat is not None and hasattr(lat, "echemRequested"):
            lat.echemRequested.connect(self._v13_open_echem)

    def _v13_echem_toggled(self, on: bool, quiet: bool = False) -> None:
        self.prefs.set("view/echem_tab", "true" if on else "false")
        if callable(getattr(self.ws, "set_echem_enabled", None)):
            self._ws("set_echem_enabled", bool(on))
            self._echem_hook()
        if on and not quiet:                            # 1.4: ticking it shows it, or says what comes first
            if getattr(self, "_ws_has_plan", False):
                self._ws("set_mode", "echem")
            else:
                self.toast("info", "Echem tab on: it shows a design once you slice a model or generate a structure.")

    def _v13_open_echem(self, design, profile=None) -> None:
        """The lattice card's Battery check.  1.4: the tab works on the generated lattice — when the card's
        lattice is not the one on screen, Generate runs first (in the background, Cancel stops it) and the tab waits
        for it."""
        if not callable(getattr(self.ws, "echem_page", None)):
            return
        lat = self.struct_card.lattice
        ps = self._plans.get("param")
        ready = bool(getattr(lat, "lattice_ready", lambda: False)()) and ps is not None and \
            ps.plan is (lat.generated or {}).get("plan")
        if not ready:
            if self.source != "param":                  # the lattice card's own lattice, in its own view
                self.set_source("param")
            if self.struct_card.current_kind() != "lattice":
                self.struct_card.kind.set_current("lattice", emit=True)
            if not self.bg.busy("generate"):
                self.generate()
            if not self.bg.busy("generate"):
                st = self.settings.state()
                why = self.struct_card.invalid_reason() or (st.error if st.prof is None else "a setting holds an "
                                                            "invalid value")
                why = plain(str(why))
                self.toast("warn", "Generate first: " + (why if len(why) <= 84 else why[:83] + "…"))
                return
        if not self.settings.echem_tab():
            self.settings.set_echem_tab(True, emit=False)
            self._v13_echem_toggled(True, quiet=True)   # switched on and remembered
        page = self.ws.echem_page()
        self._echem_hook()
        if ready:
            page.set_battery_design(None)               # the lattice on screen is the design
        else:
            self._echem_waits = True
            page.set_pending()
        self._ws("set_mode", "echem")

    def _ws(self, method: str, *args, **kw) -> bool:
        """A workspace call that never breaks a workflow: an exception is logged and shown as ONE fail toast per plan
; the shell's state (job, status bar, header, inspector) is already final when it happens."""
        try:
            getattr(self.ws, method)(*args, **kw)
            return True
        except Exception as exc:
            log.exception("workspace.%s failed", method)
            key = (method, exc.__class__.__name__)
            if key not in self._ws_errors:
                self._ws_errors.add(key)
                self.toast("fail", f"The workspace could not {WS_VERBS.get(method, 'update')} "
                                   f"({exc.__class__.__name__}: {exc}). The inspector, Export and the library still "
                                   "work — details in the log file.")
            return False

    def focus_search(self) -> None:
        self.set_panel("left", True, user=False)
        self.settings.focus_search()

    def review_values(self) -> None:
        self.set_panel("left", True, user=False)
        self.settings.focus_confirm()

    def _fill_presets(self) -> None:
        m = self.header.preset_menu
        m.clear()
        cur = self.settings.nozzle()
        for n in (H.nozzle_options() if not A.preset_error_line() else []):
            a = m.addAction(A.preset_short(n) + ("   · measured" if A.preset_is_measured(n) else ""))
            a.setToolTip(A.preset_label(n))            # v1.3: the full label
            a.setCheckable(True)
            a.setChecked(n == cur)
            a.triggered.connect(lambda _=False, n=n: self.settings.set_nozzle(n))
        self.header.preset_btn.setText(f"Preset {cur}" if cur is not None else "No preset")   # v1.4 (R27): says what
        self.header.preset_btn.setToolTip(f"Machine / nozzle preset: {A.preset_label(cur)}" if cur is not None else
                                          "The preset table could not be read")
        self.header.preset_tag.setVisible(cur is not None and A.preset_is_measured(cur))

    def _fill_recent(self) -> None:
        recent = [p for p in self.prefs.recent() if Path(p).is_file()]
        for menu in (self.header.recent_menu, self.recent_sub):
            menu.clear()
            for p in recent:
                a = menu.addAction(Path(p).name)
                a.setToolTip(p)
                a.triggered.connect(lambda _=False, p=p: self.open_model(p))
            if recent:
                menu.addSeparator()
                menu.addAction(self.a_clear_recent)
            else:
                a = menu.addAction("No recent files")
                a.setEnabled(False)
                a.setToolTip("Files you open appear here")
        self.open_card.set_recent(recent)

    def _clear_recent(self) -> None:
        self.prefs.clear_recent()
        self._fill_recent()

    # ------------------------------------------------------------------ files
    def _start_dir(self, kind: str) -> str:
        return str(self.prefs.last_dir(kind))

    def save_folder(self, files: list[tuple[str, bytes]], name: str, kind: str = "export") -> Optional[Path]:
        d = self.dialogs.folder(f"Folder for {name}", self._start_dir(kind))
        if not d:
            return None
        folder = Path(d)
        written, kept = [], []
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for n, data in files:
                target = folder / n
                if target.exists():
                    kept.append(n)                  # never replaced: the app does not delete
                    continue
                target.write_bytes(data)
                written.append(n)
        except Exception as exc:
            self.toast("fail", f"Could not save into {folder}: {exc}")
            return None
        self.prefs.set_last_dir(kind, folder)
        msg = f"Saved {len(written)} file(s) to {folder}"
        if kept:                                        # v1.3: the toast's one line says what matters first
            msg = (f"{len(kept)} already there, not replaced — saved {len(written)} file(s) to {folder}: "
                   f"{', '.join(kept[:3])}" + ("…" if len(kept) > 3 else ""))
        self.toast("ok" if not kept else "warn", msg, folder=folder)
        return folder

    def _open_file(self, title: str, filt: str, kind: str) -> Optional[str]:
        p = self.dialogs.open_path(title, self._start_dir(kind), filt)
        if p:
            self.prefs.set_last_dir(kind, Path(p).parent)
        return p

    def _pick_folder(self, title: str, start: str) -> Optional[str]:
        return self.dialogs.folder(title, start or self._start_dir("export"))

    def _lib_save_copy(self, p: Path) -> None:
        data = Path(p).read_bytes()
        rename = None
        if Path(p).suffix.lower() == ".lsp":            # a copy keeps the command inside it: its name is that command
            from ..lisp.emit import command_name
            cmd = command_name(data.decode("ascii", "replace")) or Path(p).stem
            rename = lambda stem: (None, f"this file's command is {cmd}, and a copy keeps it (export the design "
                                         "again to save it under another name)", cmd)
        self.save_bytes(data, Path(p).name, "All files (*)", "export", rename=rename)

    # ------------------------------------------------------------------ source
    def set_source(self, key: str) -> None:
        self.source = key
        if key in ("stl", "param"):
            self.a_new.setToolTip("Clear the model and its result (cancels a running slice) — Parametric keeps its "
                                  "structure" if key == "stl" else
                                  "Clear the generated structure — Slice STL keeps its model and result")
        self.header.source.set_current(key)
        self.center.setCurrentIndex(1 if key == "lib" else 0)
        if key in ("stl", "param") and key != self._view:
            self._present(key)                  # that source's own model / plan / result
        ins = self.inspector
        ins.stepper.setVisible(key == "stl")
        if key == "stl":
            ins.setup_stack.setCurrentWidget(self.model_card if self.model is not None else self.open_card)
        elif key == "param":
            ins.setup_stack.setCurrentWidget(self.struct_card)
            st = self.settings.state()
            self.struct_card.set_context(st.prof, st.passes, st.nozzle)
        else:
            ins.setup_stack.setCurrentWidget(self.lib_card)
            self.library.save_form.set_plan(self.ps.plan if self.ps else None, self.library.root_path())
            self.library.refresh()
        ins.setup_stack.setVisible(key != "lib")
        ins.action.setVisible(key != "lib")
        panel = getattr(self, "material_panel", None)          # 1.9 (C4): the Materials panel is Slice STL's
        if panel is not None:
            panel.setVisible(key == "stl" and self.model is not None)
        self._update_action()

    # ------------------------------------------------------------------ STL: load
    def open_dialog(self) -> None:
        if not self.confirm_unsaved("Opening another model"):
            return
        p = self.dialogs.open_path("Open a model", self._start_dir("mesh"), MESH_FILTER)
        if p:
            self.prefs.set_last_dir("mesh", Path(p).parent)
            self.open_model(p)

    def _dropped(self, path: str) -> None:
        if self.g3_dropped(path):               # v1.1 Phase 3 (G3): a dropped .ajslice project opens
            return
        suffix = Path(path).suffix.lower().lstrip(".")
        if suffix not in H.MESH_TYPES:
            self.toast("warn", f"{Path(path).name}: not a mesh Tartnik reads (STL, OBJ, PLY, OFF)")
            return
        self.open_model(path)

    def open_model(self, path: str) -> None:
        if Path(path).suffix.lower() == ".3mf":         # v1.6: said before anything changes
            self.toast("warn", f"{Path(path).name}: {NO_3MF_TEXT}")
            return
        if not self.confirm_unsaved("Opening another model"):
            return
        self.set_source("stl")
        self.model_card.set_loading(f"Reading {Path(path).name}…")
        self.inspector.setup_stack.setCurrentWidget(self.model_card)
        self.inspector.action.est_bar.busy("Reading the model")       # v1.3
        self.bg.submit("mesh", load_model, str(path), on_done=self._model_loaded,
                       on_error=lambda e, p=path: self._model_failed(p, e))

    def _model_failed(self, path: str, exc: BaseException) -> None:
        self.inspector.action.est_bar.finish()
        self.model_card.set_loading("")
        self.toast("fail", f"cannot read {Path(path).name}: {exc}")
        if self.model is None:
            self.inspector.setup_stack.setCurrentWidget(self.open_card)

    def _model_loaded(self, model: ModelState) -> None:
        if self.job is not None and self.job.running:
            self.job.cancel()
        self.model = model
        if hasattr(self, "material_map"):       # 1.9 (C4): a new model starts a new map; a project's keeps its own
            self.material_model_changed(new_document=not getattr(self, "_g3_loading", 0))
        self.prefs.add_recent(str(model.path))
        self._fill_recent()
        self._clear_plan("stl")
        self.model_card.set_loading("")
        self.model_card.set_model(model)
        self.model_card.set_facts(model, float(self.settings.state().prof.critical_angle_deg)
                                  if self.settings.state().prof else 40.0, None)
        self.model_card.open_design(model)      # v1.1 fix round 2 (F4): a reopened ajslice design at its own size, ×1
        self.est, self.est_key, self._ov_key = None, None, None
        self.inspector.setup_stack.setCurrentWidget(self.model_card)
        if self._view == "stl":
            self._ws_show_model(model)
        self._inputs_changed()
        self.g3_model_changed(f"Model: {model.disp}")       # v1.1 Phase 3 (G3): a new document for undo

    # ------------------------------------------------------------------ v1.0: progressive disclosure
    def set_engineering(self, on: bool, save: bool = True) -> None:
        """Engineering detail (⋯ menu, Ctrl+Shift+D): every Why dropdown, the verdict's Details, the layer's All
        ranges and the views' full captions open; remembered."""
        self.inspector.set_engineering(bool(on))
        fn = getattr(self.ws, "set_detail", None)
        if callable(fn):
            try:
                fn(bool(on))
            except Exception:
                log.exception("workspace.set_detail")
        self.a_detail.blockSignals(True)
        self.a_detail.setChecked(bool(on))
        self.a_detail.blockSignals(False)
        if save:
            self.prefs.set("ui/engineering", "1" if on else "0")
        self.settings_nav_sync()

    def _ws_show_model(self, m, mask=None, scale: float = 1.0) -> bool:
        """`workspace.show_model` of a ModelState; an optimized design with several bodies (A7) is shown one colour per
        body (when the workspace takes per-face colours), else the overhang mask as usual."""
        from .stl_panel import layer_built
        # v1.5 (B2): a design built from layers shows no faces "below the critical angle" (every ledge is flat)
        kw = dict(face_mask=None if layer_built(m) else mask, scale=scale or 1.0, name=m.disp)
        if getattr(m, "candidate", None) is not None:
            hit = getattr(m, "_bodies", None)
            if hit is None or hit[0] != self.theme:
                from . import design as D
                try:
                    fc, legend = D.body_face_rgba(m.mesh, self.theme)
                except Exception:
                    log.exception("body colours")
                    fc, legend = None, []
                hit = (self.theme, fc, legend)
                m._bodies = hit
            takes = C.takes_keywords(self.ws, "show_model")          # contracts: optional keywords (v1.1)
            if hit[1] is not None and takes:
                kw.update(face_rgba=hit[1], legend=hit[2])
        if hasattr(self, "material_map"):       # 1.9 (C4): the bodies found once per model; the material colours
            self._c4_shown(m, mask, scale)
            mat = self.material_face_rgba(m)
            if mat is not None and C.takes_keywords(self.ws, "show_model"):
                kw.update(face_rgba=mat[0], legend=mat[1])
        return self._ws("show_model", m.mesh, **kw)

    def _show_layer(self) -> None:
        if self._ink_show_layer():              # 1.9 (C2): the inks on screen — the layer of its run's own file
            return
        ps = self.ps
        if ps is None or ps.plan.n_layers == 0:
            self.inspector.layer.show_none()
            if ps is not None:
                self.inspector.layer.show_empty_plan()
            return
        try:
            k = int(self.ws.layer()) if self._ws_has_plan else 0
        except Exception:
            k = 0
        k = max(0, min(k, ps.plan.n_layers - 1))
        lv = A.layer_view(ps.plan, k, ps.statuses, self._explain(k), has_mesh=ps.mesh is not None)
        A.said_once(lv, self.inspector.verdict.shown_lines())   # v1.3 fix round: said once; v1.4 (R23): if in view
        self.inspector.layer.show_layer(lv)

    # v1.1 fix round (F2) — BEGIN
    def f2_layer_changed(self, _k: int = 0) -> None:
        """The workspace's layer changed: the inspector's layer panel follows within one interval — a THROTTLE (during
        Watch it print the 40 ms debounce restarted on every layer, so the panel read "Layer 94" with
        the view at 183 and caught up only on pause).  While it plays the interval is LAYER_FOLLOW_PLAY_MS."""
        t = self._layer_timer
        if t.isActive():
            return
        playing = False
        try:
            playing = bool(self._ws_has_plan and self.ws.print_state().get("playing"))
        except Exception:
            pass
        t.setInterval(LAYER_FOLLOW_PLAY_MS if playing else 40)
        t.start()
    # v1.1 fix round (F2) — END

    def go_layer(self, k: int) -> None:
        self._ws("set_layer", int(k))
        self._layer_timer.start()

    def _first_of(self, sev: str) -> None:
        if self.ps is not None:
            k = A.first_layer_of(self.ps.statuses, sev)
            if k is not None:
                self.go_layer(k)

    def reset(self) -> None:
        """New / Reset clears the source on screen only (round 2): in Slice STL the model, its plan and a running
        slice; in Parametric the generated structure.  The other source keeps its own state."""
        kind = self._view
        if kind == "param":
            self._clear_plan("param")
            self._show_empty("param")
        else:
            if not self.confirm_unsaved("New / Reset"):
                return
            if self.job is not None and self.job.running:
                self.job.cancel()
            self.model = None
            self._clear_plan("stl")
            self.est, self.est_key, self._ov_key = None, None, None
            self._job_msg = None
            self._pending_req = None
            if self._view == "stl":
                self._show_empty("stl")
            self.g3_model_changed("New / Reset")             # v1.1 Phase 3 (G3)
            self.material_model_changed(new_document=True)   # 1.9 (C4): no model, no map
        self.set_source(self.source if self.source != "lib" else kind)
        self._refresh_all()

    # ------------------------------------------------------------------ export / library / sheets
    def open_export(self) -> None:
        if self.ps is None:
            self.toast("info", "Slice or generate a plan first — then Export saves its files.")
            return
        ps = self.ps
        if ps.kind == "param" and self.param_stale():     # 1.9 (B7): never the export of a result from other inputs
            from .param_controller import STALE_EXPORT_TOAST
            self.toast("warn", STALE_EXPORT_TOAST)
            self._update_action()
            return
        sh = self._export_sheets.get(ps.kind)
        if sh is None or sh.key != ps.key:
            self._drop_export(ps.kind)
            from .export import ExportSheet
            sh = ExportSheet(self.centralWidget(), plan=ps.plan, summary=ps.summary, statuses=ps.statuses, key=ps.key,
                             bg=self.bg, save_bytes=self.save_bytes, save_folder=self.save_folder,
                             pick_folder=self._pick_folder, toast=self.toast,
                             last_frames_dir=str(self.prefs.last_dir("frames") / "ajslice_frames")
                             if self.prefs.get("dirs/frames") else str(Path.home() / "ajslice_frames"),
                             estimate=ps.estimate, design=(ps.optimized or {}).get("candidate"))
            if hasattr(sh, "designSaved"):
                sh.designSaved.connect(self.design_saved)
            if hasattr(sh, "optimizeRequested"):           # v1.4 (R07): the FAIL line's Optimize for AJ…
                sh.optimizeRequested.connect(lambda sh=sh: (sh.close_sheet(), self.open_optimizer()))
            if hasattr(sh, "multiRequested"):
                sh.multiRequested.connect(lambda sh=sh: (sh.close_sheet(), self.open_multi()))
            self._export_sheets[ps.kind] = sh
        if hasattr(sh, "b_optimize"):
            ok, _why = self._optimize_gate()
            sh.b_optimize.setVisible(ok and not getattr(ps, "optimized", None))
        self._export_sheet = sh
        sh.open_sheet()
        self.inspector.stepper.set_states(self._stepper_states(export=True))

    def open_save_sheet(self) -> None:
        if self.ps is None or not (self.ps.plan.columns or self.ps.plan.paths):
            self.toast("info", "Generate or slice a design first — then save it to the library.")
            return
        if self._save_sheet is None:
            self._save_sheet = SaveSheet(self.centralWidget())
            self._save_sheet.form.saveRequested.connect(self.save_to_library)
        self._save_sheet.set_context(self.ps.plan, self.library.root_path())
        self._save_sheet.open_sheet()

    def open_shortcuts(self) -> None:
        if self._shortcuts_sheet is None:
            self._shortcuts_sheet = ShortcutsSheet(self.centralWidget())
        self._shortcuts_sheet.open_sheet()

    def open_about(self) -> None:
        if self._about_sheet is None:            # the About of gui/about.py (build, git ref, preset table, licences)
            from .about import AboutSheet as AboutSheetV11
            self._about_sheet = AboutSheetV11(self.centralWidget(), whats_new=self.open_whats_new,
                                              save_path=self.dialogs.save_path, toast=self.toast)
        self._about_sheet.open_sheet()

    def open_palette(self):
        from .palette import CommandPaletteSheet
        if self._palette_sheet is None:
            self._palette_sheet = CommandPaletteSheet(self.centralWidget())
        self._palette_sheet.set_actions(self.findChildren(QAction))
        self._palette_sheet.open_sheet()
        return self._palette_sheet

    def open_multi(self):
        self.multi_sheet().open_sheet()         # 1.9 (C2): made by `multi_sheet`, which follows its results
        return self._multi_sheet

    open_multi_cli = open_multi

    # ------------------------------------------------------------------ refresh
    def _update_header(self) -> None:
        st = self.settings.state()
        h = self.header
        if st.prof is None:
            h.set_chip(h.confirm_chip, "fail", "No preset", tip=st.error or "")
        else:
            unconf = H.unconfirmed_critical(st.prof)
            if unconf:
                h.set_chip(h.confirm_chip, "warn", f"{len(unconf)} to confirm",
                           tip="Still from the preset: " + "; ".join(unconf) + ". A slice waits until each is changed "
                               "or confirmed — click to review (Settings › Process).")
            else:
                h.set_chip(h.confirm_chip, "ok", "Values confirmed",
                           tip="Arc diameter, layer height and critical angle are yours (user_supplied).")
        if self.job is None or not self.job.running:
            msg = self._job_msg
            if msg and msg[0] == "fail":
                h.set_chip(h.job_chip, "fail", "Last slice failed", tip=msg[1])
            elif msg:
                h.set_chip(h.job_chip, "info", "Cancelled", "circle-dot", tip=msg[1])
            else:
                h.set_chip(h.job_chip, "info", "Idle", "circle-dot", tip="No slice running")
        has = self.ps is not None
        self.header.export_btn.setEnabled(has)
        self.header.save_btn.setEnabled(has and bool(self.ps.plan.columns or self.ps.plan.paths))
        self.header.export_btn.setToolTip("Export… (Ctrl+E)" if has else "Export… (Ctrl+E) — slice or generate first")
        self.header.save_btn.setToolTip("Save to library… (Ctrl+Shift+S)" if self.header.save_btn.isEnabled() else
                                        "Save to library… (Ctrl+Shift+S) — generate or slice a design first")
        self.a_export.setEnabled(True)
        ok, why = self._optimize_gate()
        self.a_optimize.setEnabled(ok)
        self.a_optimize.setToolTip(why)

    def _update_status(self) -> None:
        sb = self.statusbar_w
        ps = self.ps
        st = self.settings.state()
        preset = f"preset {st.nozzle}" if st.nozzle is not None else "no preset"
        counts = feats = tm = ext = None
        model = "no model" if self._view == "stl" else "no structure generated yet"
        if ps is not None:
            counts = H.status_counts(ps.statuses) if ps.statuses else None
            f = ps.summary.get("predicted_features", ps.plan.predicted_features())
            feats = f"{int(f):,} features"
            tt = A.print_time_tile(ps.summary, ps.plan.predicted_features() == 0)
            tm = f"{tt.value} print (est.)" if tt and tt.value != "—" else None
            if tt:
                sb.time.setToolTip(tt.help)
            model = ps.plan.name
            if ps.kind == "stl" and (ps.optimized or {}).get("unsaved"):
                model = f"{ps.plan.name} · {UNSAVED_TEXT}"          # v1.1 A1
            if ps.kind == "stl" and self.model is not None and ps.mesh is not None:
                ex = [float(v) * 1000.0 for v in ps.mesh.extents]
                ext = f"{ex[0]:,.1f} × {ex[1]:,.1f} × {ex[2]:,.1f} µm"
            elif ps.kind == "param":
                from ..preview.frames import plan_bounds
                try:
                    x0, x1, y0, y1 = plan_bounds(ps.plan, 0.0)
                    ext = (f"{(x1 - x0) * 1000:,.1f} × {(y1 - y0) * 1000:,.1f} × "
                           f"{ps.plan.n_layers * ps.plan.profile.layer_height_um:,.1f} µm")
                except Exception:
                    ext = None
        elif self.model is not None and self._view == "stl":
            model = f"{self.model.disp} · not sliced yet"
            s = self._scale_eff()
            ex = self.model.info.extents_mm
            if s:
                ext = " × ".join(f"{v * s * 1000:,.1f}" for v in ex) + " µm"
        sb.set_counts(counts)
        sb.set_items(feats, tm, ext, preset, model)
        if self.job is None or not self.job.running:
            msg = self._job_msg
            sb.job.setText({"warn": "last slice cancelled — nothing written", "fail": "last slice failed"}.get(
                msg[0], "idle") if msg else "idle")
        unsaved = ps is not None and ps.kind == "stl" and bool((ps.optimized or {}).get("unsaved"))
        title = (f"{APP_TITLE} — {ps.plan.name}" + (f" · {UNSAVED_TEXT}" if unsaved else "") if ps else (
            f"{APP_TITLE} — {self.model.disp}" if self.model is not None and self._view == "stl" else APP_TITLE))
        self.setWindowTitle(self.g3_title(title) if hasattr(self, "undo") else title)   # v1.1 Phase 3 (G3): name*

    def _refresh_all(self) -> None:
        self._update_header()
        self._update_status()
        self._update_action()
        self._fill_recent()
        if self.ps is not None:
            self._show_verdict()
        self.inspector.stepper.set_states(self._stepper_states())
