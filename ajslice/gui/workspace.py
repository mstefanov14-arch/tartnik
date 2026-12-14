"""
ajslice.gui.workspace — the central workspace of the desktop application (v0.8).

`Workspace(QWidget)` implements `ajslice.gui.contracts.WorkspaceAPI` (the shell drives it only through that API):

* the viewports — Model (3D), Build-up 3D, Layer 2D and Split (2D | 3D in two panes of identical size) —
  `view3d.ModelView` / `view3d.BuildupView` / `view2d.LayerView`;
* the contextual floating toolbar (top-left of the viewport): the mode segmented control, then the tools of the views
  on screen (camera presets for 3D, the 2D toggles and the ruler, ghost, Solid / Lines and the display Z scale for the
  build-up, fit, legend, save view as PNG);
* the layer navigator under the views (`navigator.Navigator`: previous / next failure, Play, slider, the status strip,
  exact layer, read-out), hidden without a plan;
* the empty state (a quiet drop target: Open a model… / drop a mesh / Generate a structure…), drag-and-drop on the
  whole workspace at any time, the slim busy overlay of a running slice, the theme, and the OpenGL fallback.

Keys (when the workspace or a child has focus; `QShortcut`, widget-with-children context): ← / → layer ∓ 1 · PgUp /
PgDn ± 10 · Home / End · F / Shift+F next / previous failure (contracts.py, 2026-10-30) · Space play / pause · 1–4 the
modes · Ctrl+0 fit view.

It computes nothing: it shows the plan, the statuses and `explain(k)` the shell hands it (see contracts.py), with
display geometry from `viewdata` (Qt-free).  View options per user (2D toggles, ghost, Solid / Lines, Z scale, legend, PNG
folder) persist in QSettings ("Tartnik" / "ajslice", group "workspace"; `settings_org`).
"""
from __future__ import annotations

import logging
import time

import numpy as np
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt, Signal

from . import contracts as C
from . import tokens as T
from . import viewdata as VD
from .icons import icon, pixmap
from .navigator import Navigator
from .view2d import LayerView
from . import view3d as V3

MESH_SUFFIXES = (".stl", ".3mf", ".obj", ".ply", ".off")
#: the mode control's icons when the pane is too narrow for its labels
MODE_ICONS = {"model": "box", "build": "layers-3", "layer": "square", "split": "columns-2", "echem": "flask-conical"}
EXPLAIN_DELAY_MS = 140         # the explanation of a layer is fetched once the layer has stayed this long (scrubbing)
from .settings_org import APP as SETTINGS_APP, ORG as SETTINGS_ORG, user_settings   # 1.9 (settings_org)
SETTINGS_GROUP = "workspace"
log = logging.getLogger(__name__)


def _settings() -> QtCore.QSettings:
    return user_settings()                          # SETTINGS_ORG / SETTINGS_APP, carried over once


def mesh_paths(mime: QtCore.QMimeData) -> list[str]:
    """Local mesh files (stl / 3mf / obj / ply / off) in a drag's data."""
    out = []
    if mime is None or not mime.hasUrls():
        return out
    for u in mime.urls():
        if u.isLocalFile():
            p = str(Path(u.toLocalFile()))
            if Path(p).suffix.lower() in MESH_SUFFIXES:
                out.append(p)
    return out


# --------------------------------------------------------------------------- #
# the scoped stylesheet of the workspace (view-specific; the application QSS is the style.py)
# --------------------------------------------------------------------------- #
def workspace_qss(theme: str) -> str:
    p = T.palette(theme)
    ui, mono = T.FONT_UI, T.FONT_MONO
    r_sm, r_md, r_lg = T.RADIUS["sm"], T.RADIUS["md"], T.RADIUS["lg"]
    s1 = VD.mix(p["surface_1"], p["viewport_bottom"], 0.0)
    r, g, b, _ = T.rgba(p["viewport_bottom"])
    veil = f"rgba({r}, {g}, {b}, 0.72)"           # behind captions: legible over grid lines and geometry
    return f"""
#wsStage {{ background: {p['viewport_bottom'][:7]}; }}
#wsDivider {{ background: {p['border'][:7]}; }}
QLabel#wsCaption {{ color: {p['text_muted'][:7]}; font-size: 12px; background: {veil}; border-radius: {r_sm}px;
    padding: 3px 6px; }}
QLabel#wsChip {{ color: {p['text_muted'][:7]}; font-size: 11px; font-weight: 600; letter-spacing: 0.6px;
    background: transparent; padding: 2px 0px; }}
QLabel#wsReadout {{ font-family: "{mono}"; font-size: 12px; color: {p['text_2'][:7]};
    background: {s1}; border: 1px solid {p['border'][:7]}; border-radius: {r_sm}px; padding: 2px 8px; }}
QLabel#wsMessage {{ color: {p['text'][:7]}; font-size: 15px; font-weight: 600; background: {p['surface_1'][:7]};
    border: 1px solid {p['border_strong'][:7]}; border-radius: {r_md}px; padding: 12px 18px; }}
#wsNavigator {{ background: {p['surface_0'][:7]}; border-top: 1px solid {p['border'][:7]}; }}
QLabel#wsNavReadout {{ font-size: 12px; color: {p['text_2'][:7]}; }}
QLabel#wsCounts {{ font-size: 11px; color: {p['text_muted'][:7]}; }}
QLabel#wsOf {{ color: {p['text_muted'][:7]}; font-size: 12px; font-weight: 400; }}
QSpinBox#wsLayerSpin {{ font-family: "{mono}"; font-size: 13px; min-height: 22px; }}
#wsFallback {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p['viewport_top'][:7]},
    stop:1 {p['viewport_bottom'][:7]}); }}
QLabel#wsFallbackTitle {{ color: {p['text'][:7]}; font-size: 15px; font-weight: 600; }}
#wsEmpty {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p['viewport_top'][:7]},
    stop:1 {p['viewport_bottom'][:7]}); }}
QLabel#wsEmptyTitle {{ color: {p['text'][:7]}; font-size: 17px; font-weight: 600; }}
QLabel#wsEmptyText {{ color: {p['text_muted'][:7]}; font-size: 13px; }}
QLabel#wsEmptyFoot {{ color: {p['text_muted'][:7]}; font-size: 11px; }}
#wsBusy {{ background: {p['surface_1'][:7]}; border: 1px solid {p['border_strong'][:7]}; border-radius: {r_md}px; }}
QLabel#wsBusyText {{ color: {p['text_2'][:7]}; font-size: 12px; }}
QToolButton#wsCam {{ font-size: 11px; font-weight: 600; padding: 3px 7px; color: {p['text_muted'][:7]}; }}
QToolButton#wsCam:hover {{ color: {p['text'][:7]}; }}
QToolButton#wsZ {{ font-family: "{mono}"; font-size: 12px; padding: 3px 7px; }}
QFrame#wsTbDivider {{ background: {p['border'][:7]}; min-width: 1px; max-width: 1px; }}
QToolButton#wsWatch {{ font-size: 12px; font-weight: 600; padding: 3px 10px 3px 6px; color: {p['accent_text'][:7]};
    background: transparent; border: 1px solid {p['accent_text'][:7]}; border-radius: {r_sm}px; }}
QToolButton#wsWatch:hover {{ background: {p['surface_3'][:7]}; }}
QToolButton#wsWatch:pressed {{ background: {p['surface_4'][:7]}; }}
QToolButton#wsWatch:checked {{ color: {p['text'][:7]}; background: {p['surface_2'][:7]};
    border: 1px solid {p['border_strong'][:7]}; }}
QToolButton#wsWatch:disabled {{ color: {p['text_disabled'][:7]}; background: {p['surface_1'][:7]};
    border: 1px solid {p['border'][:7]}; }}
QSpinBox#wsWatchEnd {{ font-family: "{mono}"; font-size: 12px; min-height: 22px; }}
"""


# --------------------------------------------------------------------------- #
# the floating toolbar
# --------------------------------------------------------------------------- #
class Toolbar(QtWidgets.QFrame):
    """A contextual tool strip: ONE row of tool groups.  Groups that do not fit the pane collapse, from the
    end, into a "⋯" overflow menu that mirrors their tools (same names, icons, checked states, sub-menus); a group
    never splits.  The workspace assigns the groups (in split mode the 3D tools float over the 3D pane)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("role", "toolbar")
        self.setObjectName("wsToolbar")
        self.groups: list[QtWidgets.QWidget] = []
        self.overflow: list[QtWidgets.QWidget] = []
        self.dividers: list[QtWidgets.QFrame] = []
        self.pad = 4
        self.gap = 6
        self.max_w = 10_000
        self.theme = T.DEFAULT_THEME
        # no QGraphicsEffect shadow: an effect over a GL view is re-rendered on every 3D frame (measured); the strip
        # separates from the view by its surface and hairline border instead
        self.more = QtWidgets.QToolButton(self)
        self.more.setProperty("role", "tool")
        self.more.setObjectName("wsMore")
        self.more.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.more.setToolTip("More tools")
        self.more.setAccessibleName("More tools")
        self.more.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
        self.more.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = QtWidgets.QMenu(self.more)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.more.setMenu(self.menu)
        self.more.setVisible(False)
        self.set_theme(self.theme)

    def set_theme(self, theme: str):
        self.theme = theme
        self.more.setIcon(icon("ellipsis", "text_2", theme=theme, active_role="text"))

    @staticmethod
    def make_group(widgets: Sequence[QtWidgets.QWidget]) -> QtWidgets.QWidget:
        g = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(g)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        for w in widgets:
            w.setParent(g)
            lay.addWidget(w)
        return g

    def set_groups(self, groups: Sequence[QtWidgets.QWidget]):
        for g in self.groups:
            if g not in groups and g.parentWidget() is self:
                g.setVisible(False)
        self.groups = list(groups)
        for g in self.groups:
            if g.parentWidget() is not self:
                g.setParent(self)
            g.setVisible(True)
        while len(self.dividers) < len(self.groups) + 1:
            d = QtWidgets.QFrame(self)
            d.setObjectName("wsTbDivider")
            self.dividers.append(d)
        self.setVisible(bool(self.groups))
        self.relayout()

    def natural_width(self) -> int:
        w = 2 * self.pad
        for i, g in enumerate(self.groups):
            w += g.sizeHint().width() + (0 if i == 0 else 2 * self.gap + 1)
        return w

    def relayout(self, max_w: Optional[int] = None):
        if max_w is not None:
            self.max_w = max(80, int(max_w))
        for d in self.dividers:
            d.setVisible(False)
        widths = [g.sizeHint().width() for g in self.groups]
        sep = 2 * self.gap + 1
        more_w = self.more.sizeHint().width()
        n_fit = len(self.groups)
        if self.natural_width() > self.max_w:
            # keep groups from the start while they and the "⋯" button fit; the first group always stays
            x = self.pad
            n_fit = 0
            for i, w in enumerate(widths):
                need = x + (0 if i == 0 else sep) + w + sep + more_w + self.pad
                if i > 0 and need > self.max_w:
                    break
                x += (0 if i == 0 else sep) + w
                n_fit = i + 1
        shown, self.overflow = self.groups[:n_fit], self.groups[n_fit:]
        x, h = self.pad, 0
        for i, g in enumerate(self.groups):
            if g in self.overflow:
                g.setVisible(False)
                continue
            g.setVisible(True)
            sz = g.sizeHint()
            if i > 0:
                d = self.dividers[i]
                d.setGeometry(x + self.gap, self.pad + 5, 1, max(10, sz.height() - 10))
                d.setVisible(True)
                x += sep
            g.setGeometry(x, self.pad, sz.width(), sz.height())
            x += sz.width()
            h = max(h, sz.height())
        self.more.setVisible(bool(self.overflow))
        if self.overflow:
            ms = self.more.sizeHint()
            h = max(h, ms.height())
            d = self.dividers[len(self.groups)]
            d.setGeometry(x + self.gap, self.pad + 5, 1, max(10, h - 10))
            d.setVisible(True)
            x += sep
            self.more.setGeometry(x, self.pad + (h - ms.height()) // 2, ms.width(), ms.height())
            x += ms.width()
        self.setFixedSize(max(x + self.pad, 10), h + 2 * self.pad)

    # the overflow menu mirrors the hidden tools (built when it opens, so states are current)
    @staticmethod
    def _buttons(w: QtWidgets.QWidget) -> list:
        out = []
        lay = w.layout()
        if lay is None:
            return out
        for i in range(lay.count()):
            c = lay.itemAt(i).widget()
            if isinstance(c, QtWidgets.QToolButton):
                out.append(c)
            elif c is not None:
                out += Toolbar._buttons(c)
        return out

    def _fill_menu(self):
        self.menu.clear()
        for gi, g in enumerate(self.overflow):
            if getattr(g, "title", ""):                 # v1.4 (R26): the group's name heads its tools
                self.menu.addSection(g.title)
            elif gi:
                self.menu.addSeparator()
            for b in self._buttons(g):
                name = b.accessibleName() or b.text() or b.toolTip().split(" (")[0]
                if b.menu() is not None:
                    sub = self.menu.addMenu(b.icon(), name)
                    sub.addActions(b.menu().actions())
                    continue
                a = self.menu.addAction(b.icon(), name)
                a.setToolTip(b.toolTip())
                a.setEnabled(b.isEnabled())
                if b.isCheckable():
                    a.setCheckable(True)
                    a.setChecked(b.isChecked())
                a.triggered.connect(lambda _=False, bb=b: bb.click())


# --------------------------------------------------------------------------- #
# overlays: empty state, busy, drop
# --------------------------------------------------------------------------- #
class EmptyState(QtWidgets.QWidget):
    """No model yet: a quiet drop target with the two actions."""

    openClicked = Signal()
    generateClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wsEmpty")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.theme = T.DEFAULT_THEME
        self.hover = False
        col = QtWidgets.QVBoxLayout(self)
        col.addStretch(1)
        box = QtWidgets.QWidget(self)
        self.box = box
        bl = QtWidgets.QVBoxLayout(box)
        bl.setContentsMargins(48, 40, 48, 36)
        bl.setSpacing(8)
        self.icon = QtWidgets.QLabel(box)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bl.addWidget(self.icon)
        bl.addSpacing(6)
        self.title = QtWidgets.QLabel("Open a model", box)
        self.title.setObjectName("wsEmptyTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bl.addWidget(self.title)
        self.text = QtWidgets.QLabel("or drop an STL, OBJ, PLY or OFF file here", box)   # v1.6: no 3MF
        self.text.setObjectName("wsEmptyText")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text.setWordWrap(True)
        bl.addWidget(self.text)
        bl.addSpacing(10)
        row = QtWidgets.QHBoxLayout()
        self._row = row
        row.setSpacing(8)
        row.addStretch(1)
        self.open_btn = QtWidgets.QPushButton("Open a model…", box)
        self.open_btn.setProperty("role", "primary")
        self.open_btn.setToolTip("Open an STL, OBJ, PLY or OFF mesh")
        self.open_btn.clicked.connect(self.openClicked)
        self.gen_btn = QtWidgets.QPushButton("Generate a structure…", box)
        self.gen_btn.setProperty("role", "ghost")
        self.gen_btn.setToolTip("A parametric structure: pillar grid, pad, wavy wall or the calibration coupon")
        self.gen_btn.clicked.connect(self.generateClicked)
        row.addWidget(self.open_btn)
        row.addWidget(self.gen_btn)
        row.addStretch(1)
        bl.addLayout(row)
        bl.addSpacing(14)
        self.foot = QtWidgets.QLabel("Tartnik turns a mesh into an AutoLISP print program for the Optomec AJ300 — "
                                     "every length in µm.", box)
        self.foot.setObjectName("wsEmptyFoot")
        self.foot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.foot.setWordWrap(True)                  # Wraps in a narrow viewport, never clipped
        bl.addWidget(self.foot)
        h = QtWidgets.QHBoxLayout()
        h.addStretch(1)
        h.addWidget(box)
        h.addStretch(1)
        col.addLayout(h)
        col.addStretch(1)
        self.set_theme(self.theme)

    KINDS = ("stl", "param")
    kind = "stl"

    def set_kind(self, kind: str):
        """'stl' — no model: a drop target, Open a model… (primary) and Generate a structure…; 'param' — Parametric
        with nothing generated yet: Generate a structure… (primary) and "or open a model…", no drop-target text
        (round 2)."""
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS} (got {kind!r})")
        self.kind = kind
        for b, prim in ((self.open_btn, kind == "stl"), (self.gen_btn, kind == "param")):
            b.setProperty("role", "primary" if prim else "ghost")
            b.style().unpolish(b)
            b.style().polish(b)
        row = self.open_btn.parentWidget().layout() if self.open_btn.parentWidget() else None
        if kind == "stl":
            self.title.setText("Open a model")
            self.text.setText("or drop an STL, OBJ, PLY or OFF file here")
            self.open_btn.setText("Open a model…")
            self.gen_btn.setText("Generate a structure…")
            self.gen_btn.setToolTip("A parametric structure: pillar grid, pad, wavy wall or the calibration coupon")
            self.foot.setText("Tartnik turns a mesh into an AutoLISP print program for the Optomec AJ300 — every "
                              "length in µm.")
        else:
            # v1.4 (R22): the structure's settings are the card on the right — the centre says so, and its button is
            # that card's Generate (the same action)
            self.title.setText("Generate a structure")
            self.text.setText("Pick its kind and size in the card on the right, then Generate.")
            self.gen_btn.setText("Generate")
            self.gen_btn.setToolTip("Builds the structure set in the card on the right (Ctrl+Enter)")
            self.open_btn.setText("Open a model…")             # v1.3: a button says ≤ 3 words
            self.foot.setText("A generated structure is printed exactly as the generator writes it — every length "
                              "in µm.")
        # the main action first
        lay = self._row
        for w in (self.open_btn, self.gen_btn):
            lay.removeWidget(w)
        first, second = (self.open_btn, self.gen_btn) if kind == "stl" else (self.gen_btn, self.open_btn)
        lay.insertWidget(1, first)
        lay.insertWidget(2, second)
        self.set_theme(self.theme)

    def set_theme(self, theme: str):
        self.theme = theme
        pal = T.palette(theme)
        self.icon.setPixmap(pixmap("file-up" if self.kind == "stl" else "grid-3x3", 36, pal["text_muted"],
                                   device_pixel_ratio=max(1.0, self.devicePixelRatioF())))
        self.update()

    def set_hover(self, on: bool):
        self.hover = bool(on)
        self.update()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.box.setMaximumWidth(max(240, min(560, self.width() - 48)))
        bl = self.box.layout()
        m = 48 if self.width() >= 520 else 20
        bl.setContentsMargins(m, 40 if self.height() >= 420 else 20, m, 36 if self.height() >= 420 else 18)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        pal = T.palette(self.theme)
        r = QRectF(self.box.geometry()).adjusted(0.5, 0.5, -0.5, -0.5)
        pen = QtGui.QPen(QtGui.QColor((pal["accent"] if self.hover else
                                       (pal["border_strong"] if self.kind == "stl" else pal["border"]))[:7]), 1.2)
        if self.kind == "stl" or self.hover:            # the dashed frame says "drop here" — only where it applies
            pen.setDashPattern([5, 4])
        p.setPen(pen)
        fill = QtGui.QColor(pal["surface_1"][:7])
        fill.setAlpha(140)
        p.setBrush(fill)
        p.drawRoundedRect(r, T.RADIUS["lg"], T.RADIUS["lg"])
        p.end()

    def mouseDoubleClickEvent(self, ev):
        (self.openClicked if self.kind == "stl" else self.generateClicked).emit()


class BusyOverlay(QtWidgets.QWidget):
    """While a slice runs: the views dimmed (still usable underneath), a thin indeterminate bar + the text on top."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.theme = T.DEFAULT_THEME
        self.card = QtWidgets.QFrame(self)
        self.card.setObjectName("wsBusy")
        lay = QtWidgets.QVBoxLayout(self.card)
        lay.setContentsMargins(14, 8, 14, 10)
        lay.setSpacing(6)
        self.label = QtWidgets.QLabel(self.card)
        self.label.setObjectName("wsBusyText")
        lay.addWidget(self.label)
        self.bar = QtWidgets.QProgressBar(self.card)
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        lay.addWidget(self.bar)
        self.setVisible(False)

    def set_text(self, text: Optional[str]):
        if text is None:
            self.setVisible(False)
            return
        self.label.setText(str(text))
        self.setVisible(True)
        self.raise_()
        self.relayout()

    def relayout(self):
        p = self.parentWidget()
        if p is not None:
            self.setGeometry(p.rect())
        self.card.adjustSize()
        w = max(320, min(self.card.sizeHint().width() + 40, self.width() - 40))
        self.card.setFixedWidth(w)
        self.card.move((self.width() - w) // 2, int(getattr(self, "top", 14)))

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        c = QtGui.QColor(T.palette(self.theme)["bg_app"][:7])
        c.setAlpha(110)
        p.fillRect(self.rect(), c)
        p.end()


class NoticeCard(QtWidgets.QWidget):
    """A one-line message card under the toolbars (e.g. a PNG that could not be written): icon + text, no scrim."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.theme = T.DEFAULT_THEME
        self.top = 14
        self.card = QtWidgets.QFrame(self)
        self.card.setObjectName("wsBusy")
        lay = QtWidgets.QHBoxLayout(self.card)
        lay.setContentsMargins(12, 8, 14, 8)
        lay.setSpacing(8)
        self.icon = QtWidgets.QLabel(self.card)
        lay.addWidget(self.icon)
        self.label = QtWidgets.QLabel(self.card)
        self.label.setObjectName("wsBusyText")
        self.label.setWordWrap(True)
        lay.addWidget(self.label, 1)
        self.setVisible(False)

    def set_text(self, text: Optional[str], sev: str = "info"):
        if text is None:
            self.setVisible(False)
            return
        sp = T.status_parts(sev, self.theme)
        self.icon.setPixmap(pixmap(sp["icon"], 16, sp["fill"]))
        self.label.setText(str(text))
        self.setVisible(True)

    def relayout(self):
        p = self.parentWidget()
        if p is not None:
            self.setGeometry(p.rect())
        w = max(260, min(520, self.width() - 40))
        self.card.setFixedWidth(w)
        self.card.adjustSize()
        self.card.move((self.width() - w) // 2, int(self.top))


class DropOverlay(QtWidgets.QWidget):
    """A drag over the workspace: an accent frame and the file it would open."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.theme = T.DEFAULT_THEME
        self.text = ""
        self.setVisible(False)

    def show_for(self, text: str):
        self.text = text
        p = self.parentWidget()
        if p is not None:
            self.setGeometry(p.rect())
        self.setVisible(True)
        self.raise_()
        self.update()

    def paintEvent(self, ev):
        pal = T.palette(self.theme)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        c = QtGui.QColor(pal["bg_app"][:7])
        c.setAlpha(120)
        p.fillRect(self.rect(), c)
        pen = QtGui.QPen(QtGui.QColor(pal["accent"][:7]), 2)
        pen.setDashPattern([6, 4])
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(10, 10, -10, -10), T.RADIUS["lg"], T.RADIUS["lg"])
        f = T.qfont("heading")
        p.setFont(f)
        p.setPen(QtGui.QColor(pal["text"][:7]))
        p.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, self.text)
        p.end()


class PrintBar(QtWidgets.QFrame):
    """The Watch it print controls (v1.0 Print, v1.1 A4), floating over the pane that plays: restart the layer, play /
    pause, step one feature, step one layer, scrub (within the layer; the navigator's slider picks the layer), the
    speed multiplier (×0.5 … ×16), play up to layer N, skip repeated layers, the layers below, the coverage overlay,
    the read-out, Save as video…, Stop (Esc).  The marker moves at ONE constant on-screen speed (a uniform
    speed: it is not a physics simulation) — the multiplier is the only speed control."""

    def __init__(self, ws: "Workspace", parent=None):
        super().__init__(parent)
        from . import playback as PB
        self.ws = ws
        self.setProperty("role", "printbar")
        self.setObjectName("wsPrintBar")
        # v1.6: two rows when the pane is too narrow for one (Split at 1440 px put the "1 / 2"
        # counter under two icons) — the transport and the scrubber above, the rest below
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 8, 4)
        outer.setSpacing(4)
        lay = QtWidgets.QHBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._row2 = QtWidgets.QHBoxLayout()
        self._row2.setContentsMargins(0, 0, 0, 0)
        self._row2.setSpacing(4)
        outer.addLayout(lay)
        outer.addLayout(self._row2)
        self._row1 = lay
        self._wrapped = False

        def tool(icon_name, tip, slot, checkable=False):
            b = QtWidgets.QToolButton(self)
            b.setProperty("role", "tool")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(tip)
            b.setAccessibleName(tip.split(" (")[0].split(" — ")[0])
            b.setCheckable(checkable)
            b._icon_name = icon_name
            b.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
            (b.toggled if checkable else b.clicked).connect(slot)
            lay.addWidget(b)
            return b
        self.restart = tool("skip-back", "Back to the start of the layer", lambda: ws.print_seek(0.0))
        self.play = tool("play", "Play / pause the print (Space while Print is on)", lambda: ws.print_play())
        self.step = tool("skip-forward", "Step one feature", lambda: ws.print_step())
        self.step_layer = tool("chevrons-right", "Step one layer — the rest of this layer printed, the next one starts",
                               lambda: ws.print_step_layer())
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, 1000)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.setToolTip("Scrub through the layer's print")
        self.slider.setAccessibleName("Scrub the print")
        self.slider.setMinimumWidth(80)
        self.slider.sliderMoved.connect(lambda v: ws.print_seek(v / 1000.0))
        self.slider.valueChanged.connect(lambda v: ws.print_seek(v / 1000.0) if self.slider.isSliderDown() else None)
        lay.addWidget(self.slider, 1)
        self.speed = QtWidgets.QToolButton(self)
        self.speed.setObjectName("wsZ")
        self.speed.setProperty("role", "tool")
        self.speed.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed.setToolTip("Playback speed — one constant on-screen speed × this multiplier (not the machine's "
                              "scan speed)")
        self.speed.setAccessibleName("Playback speed")
        self.speed.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QtWidgets.QMenu(self.speed)
        ag = QtGui.QActionGroup(m)
        self.speed_actions = {}
        for v in PB.SPEEDS:
            a = m.addAction(f"× {v:g}")
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, vv=v: ws.set_print_speed(vv))
            ag.addAction(a)
            self.speed_actions[v] = a
        self.speed.setMenu(m)
        lay.addWidget(self.speed)
        # v1.1 A4: up to which layer the playback runs (default the last one)
        self.end = QtWidgets.QSpinBox(self)
        self.end.setObjectName("wsWatchEnd")
        self.end.setPrefix("to layer ")
        self.end.setKeyboardTracking(False)
        self.end.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.end.setToolTip("Play up to this layer (a chosen range: from the layer on screen to this one)")
        self.end.setAccessibleName("Play up to layer")
        self.end.valueChanged.connect(lambda v: ws.set_watch_end(int(v)))
        lay.addWidget(self.end)
        self.skip = tool("layers", "Skip repeated layers — a run of identical layers plays once, then jumps",
                         lambda on: ws.set_skip_repeats(on), checkable=True)
        self.below = tool("layers-2", "Show the layers below, printed (cumulative)", lambda on: ws.set_print_below(on),
                          checkable=True)
        self.cov = tool("scan", "Coverage overlay — gaps red, spill amber, printed twice tinted", lambda on:
                        ws.set_print_coverage(on), checkable=True)
        self.cov.blockSignals(True)
        self.cov.setChecked(True)
        self.cov.blockSignals(False)
        self.readout = QtWidgets.QLabel(self)
        self.readout.setObjectName("wsCounts")
        lay.addWidget(self.readout)
        self.video = tool("image", "Save as video… — this playback over a range of layers, as MP4 or GIF",
                          lambda: ws.save_video_dialog())
        self.stop = tool("x", "Stop watching (Esc)", lambda: ws.stop_watch())
        self._tail = [self.speed, self.end, self.skip, self.below, self.cov, self.readout, self.video, self.stop]
        self.set_theme(ws.theme)

    def one_row_width(self) -> int:
        """The width every control needs on one row (the scrubber at its minimum) — v1.6 (G15)."""
        ws = [self.restart, self.play, self.step, self.step_layer, *self._tail]
        n = len(ws) + 1
        return (14 + sum(max(w.sizeHint().width(), w.minimumSizeHint().width()) for w in ws)
                + self.slider.minimumWidth() + 4 * (n - 1) + 16)

    def fit(self, width: int) -> None:
        """v1.6 (G15): one row when `width` holds every control, else two (nothing sits under another)."""
        wrap = int(width) < self.one_row_width()
        if wrap != self._wrapped:
            self._wrapped = wrap
            dst = self._row2 if wrap else self._row1
            if wrap:
                self._row2.addWidget(self.speed)
                self._row2.addWidget(self.end)
                for w in (self.skip, self.below, self.cov):
                    self._row2.addWidget(w)
                self._row2.addStretch(1)
                for w in (self.readout, self.video, self.stop):
                    self._row2.addWidget(w)
            else:
                while self._row2.count():
                    it = self._row2.takeAt(0)
                    if it.widget() is not None:
                        dst.addWidget(it.widget())
        self.setFixedWidth(int(width))
        self.adjustSize()

    def set_theme(self, theme: str):
        for b in (self.restart, self.play, self.step, self.step_layer, self.skip, self.below, self.cov, self.video,
                  self.stop):
            b.setIcon(icon(b._icon_name, "text_2", theme=theme, active_role="text"))

    def set_playing(self, on: bool):
        self.play._icon_name = "pause" if on else "play"
        self.play.setIcon(icon(self.play._icon_name, "text_2", theme=self.ws.theme, active_role="text"))
        self.play.setToolTip(("Pause" if on else "Play") + " the print (Space while Print is on)")


class Stage(QtWidgets.QWidget):
    """The viewport area; the workspace places the panes itself (no reparenting of GL widgets between modes)."""

    resized = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wsStage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.resized.emit()


# --------------------------------------------------------------------------- #
# the workspace
# --------------------------------------------------------------------------- #
class Workspace(QtWidgets.QWidget):
    """The central workspace (contracts.WorkspaceAPI)."""

    layerChanged = Signal(int)
    modeChanged = Signal(str)
    printModeChanged = Signal(bool)    # v1.3 fix round (2026-11-07): the view's coverage chip shows (the card's hides)
    openRequested = Signal()
    fileDropped = Signal(str)
    parametricRequested = Signal()
    viewSaved = Signal(str)            # fix round: a file the workspace wrote (Save view as PNG…)
    splitMenuRequested = Signal(int, object)   # 1.9 (C3): the layer slider's Split here menu, for layer k (int, QMenu)
    modelClicked = Signal(float, float, object)   # 1.9 (C4): a click (no drag) in the model view: x, y, its camera

    def __init__(self, parent=None, *, gl: Optional[bool] = None, persist: bool = True, theme: str = T.DEFAULT_THEME):
        super().__init__(parent)
        self.setObjectName("wsWorkspace")
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.theme = theme
        self.persist = bool(persist)
        self._mode = "model"
        self._k = 0
        self._echem_on = False                  # v1.3: the Echem mode (Settings › Ink › Show Echem tab)
        self._echem = None                      # its EchemPage, made on first use
        self.pd: Optional[VD.PlanData] = None
        self.md: Optional[VD.ModelData] = None
        self._has_model = False
        self._build_stale = True
        self._layer_stale = True
        self._busy: Optional[str] = None
        st = V3.gl_status() if gl is None else (V3.GLStatus(True) if gl else V3.GLStatus(False, "OpenGL disabled"))
        self.gl = st
        self.perf: dict[str, float] = {}

        # ---- the stage and its panes
        self.stage = Stage(self)
        self.stage.resized.connect(self._layout_stage)
        # ---- v1.0 print playback (PLAN §3 B)
        from . import playback as PB
        self._print = False
        self._ptl = None
        self._ps = 0.0
        self._pk = -1
        self._pspeed = 4.0
        self._pplaying = False
        self._pbelow_on = False
        self._pcov_on = True
        self._psource = ""
        self._perror = None
        self._seq_cache: dict = {}
        self._cov_cache: dict = {}
        self._ptimer = QtCore.QTimer(self)
        self._ptimer.setInterval(PB.TICK_MS)
        self._ptimer.setTimerType(Qt.TimerType.PreciseTimer)
        self._ptimer.timeout.connect(self._print_timer)
        # v1.1 A4 — Watch it print: layer after layer up to `_pend`, one clock for 2D and 3D, frames dropped (never
        # fallen behind), runs of identical layers skipped, the 3D layer k appended to (never rebuilt per frame)
        self._pend: Optional[int] = None
        self._pskip = False                      # every layer plays unless "skip repeated layers" is on
        self._plast: Optional[float] = None
        self.frames_dropped = 0
        self.layers_skipped = 0
        self._pseg = None
        self._sig_cache: dict = {}
        self._tot_cache: dict = {}
        self._cov_timer = QtCore.QTimer(self)
        self._cov_timer.setSingleShot(True)
        self._cov_timer.setInterval(EXPLAIN_DELAY_MS)
        self._cov_timer.timeout.connect(self._fetch_coverage)
        self._cov_pool = None
        self._cov_future = None
        self._cov_poll = QtCore.QTimer(self)
        self._cov_poll.setInterval(30)
        self._cov_poll.timeout.connect(self._poll_coverage)
        self.printbar = PrintBar(self, self.stage)
        self.printbar.setVisible(False)
        self.ticks = 0
        self.tick_log: list = []                      # (s, marker) per tick — tests: equal distance per tick

        self.layer_view = LayerView(self.stage)
        if st.ok:
            try:
                self.model_view = V3.make_model_view(self.stage)
                self.build_view = V3.make_buildup_view(self.stage)
            except Exception as exc:                      # a broken GL stack: the 2D view still works
                self.gl = V3.GLStatus(False, f"3D view could not start ({exc.__class__.__name__}: {exc})")
                self.model_view = V3.GLFallback("Model", self.gl.reason, self.stage)
                self.build_view = V3.GLFallback("Build-up 3D", self.gl.reason, self.stage)
        else:
            self.model_view = V3.GLFallback("Model", st.reason, self.stage)
            self.build_view = V3.GLFallback("Build-up 3D", st.reason, self.stage)
        for v in (self.model_view, self.build_view):
            sig = getattr(v, "glFailed", None)
            if sig is not None:
                sig.connect(self._on_gl_failed)
        clicked = getattr(self.model_view, "clicked", None)        # 1.9 (C4): a click picks a body
        if clicked is not None:
            clicked.connect(self._model_clicked)
        ready = getattr(self.build_view, "solidReady", None)     # 1.9: the solid's build time (wall s), as buildup_s
        if ready is not None:
            ready.connect(lambda: self.perf.__setitem__("solid_s", float(self.build_view.solid_build_s or 0.0)))
        self.divider = QtWidgets.QFrame(self.stage)
        self.divider.setObjectName("wsDivider")
        self.empty = EmptyState(self.stage)
        self.empty.openClicked.connect(self.openRequested)
        self.empty.generateClicked.connect(self.parametricRequested)
        self.busy = BusyOverlay(self.stage)
        self._notice = NoticeCard(self.stage)
        self.drop = DropOverlay(self)
        self.toolbar = Toolbar(self.stage)           # over the stage's top-left (the 2D pane in split mode)
        self.toolbar3d = Toolbar(self.stage)         # split mode: the 3D tools over the 3D pane
        self.groups: dict[str, QtWidgets.QWidget] = {}
        self._build_toolbar()

        # ---- the navigator
        self.nav = Navigator(self)
        self.nav.layerRequested.connect(self._nav_layer)
        self.nav.playToggled.connect(self._play_toggled)
        self.nav.watchToggled.connect(lambda on: self.watch(on))
        self.nav.splitMenuRequested.connect(self.splitMenuRequested)
        self.nav.spin.setAcceptDrops(False)
        self.nav.spin.lineEdit().setAcceptDrops(False)
        self.nav.setVisible(False)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.stage, 1)
        lay.addWidget(self.nav, 0)

        self._explain_timer = QtCore.QTimer(self)
        self._explain_timer.setSingleShot(True)
        self._explain_timer.setInterval(EXPLAIN_DELAY_MS)
        self._explain_timer.timeout.connect(self._fetch_explain)

        self._shortcuts()
        self._load_settings()
        self.set_theme(theme)
        self.show_empty()

    # ================================================================ toolbar
    def _tool(self, name: str, tip: str, *, checkable: bool = False, slot: Optional[Callable] = None,
              obj: Optional[str] = None, text: Optional[str] = None) -> QtWidgets.QToolButton:
        b = QtWidgets.QToolButton()
        b.setProperty("role", "tool")
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setToolTip(tip)
        b.setAccessibleName(tip.split(" (")[0].split(" — ")[0])
        b.setCheckable(checkable)
        b._icon_name = name
        if text is not None:
            b.setText(text)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        else:
            b.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
        if obj:
            b.setObjectName(obj)
        if slot is not None:
            (b.toggled if checkable else b.clicked).connect(slot)
        return b

    def _build_toolbar(self):
        add = lambda name, ws_: self.groups.__setitem__(name, Toolbar.make_group(ws_))
        # modes (segmented)
        seg = QtWidgets.QFrame()
        seg.setProperty("role", "segmented")
        sl = QtWidgets.QHBoxLayout(seg)
        sl.setContentsMargins(2, 2, 2, 2)
        sl.setSpacing(2)
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_btns: dict[str, QtWidgets.QToolButton] = {}
        for i, m in enumerate(C.MODES, 1):
            b = QtWidgets.QToolButton(seg)
            b.setProperty("role", "segment")
            b.setText(C.MODE_LABELS[m])
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip({"model": "The model as loaded on the build plate",
                          "build": "The planned deposits of every layer up to this one, in 3D",
                          "layer": "What this layer deposits, top down",
                          "split": "Layer 2D and Build-up 3D side by side, the same size"}[m] + f" ({i})")
            b.setAccessibleName(C.MODE_LABELS[m])
            b.clicked.connect(lambda _=False, mm=m: self.set_mode(mm))
            self.mode_group.addButton(b)
            sl.addWidget(b)
            self.mode_btns[m] = b
        for i, m in enumerate(C.OPTIONAL_MODES, len(C.MODES) + 1):     # v1.3: shown only while on
            b = QtWidgets.QToolButton(seg)
            b.setProperty("role", "segment")
            b.setText(C.MODE_LABELS[m])
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip({"echem": "Diffusion map, unit cell, math and the battery check"}.get(m, "") + f" ({i})")
            b.setAccessibleName(C.MODE_LABELS[m])
            b.clicked.connect(lambda _=False, mm=m: self.set_mode(mm))
            b.setVisible(False)
            self.mode_group.addButton(b)
            sl.addWidget(b)
            self.mode_btns[m] = b
        add("modes", [seg])
        # camera presets
        self.cam_btns = {}
        cams = []
        for c in C.CAMERAS:
            b = self._tool("", f"{c.capitalize()} view", obj="wsCam", text=c.capitalize(),
                           slot=lambda _=False, cc=c: self.set_camera(cc))
            b.setAccessibleName(f"{c.capitalize()} view")
            self.cam_btns[c] = b
            cams.append(b)
        add("camera", cams)
        # build-up
        self.ghost_btn = self._tool("ghost", "Ghost of the scaled STL (translucent, display only)", checkable=True,
                                    slot=self._set_ghost)
        self.z_btn = self._tool("", "Z display scale — exaggerates the height on screen only (the parts are very "
                                    "flat); every number stays true", obj="wsZ", text="Z ×1")
        self.z_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.z_btn.setAccessibleName("Z display scale")
        menu = QtWidgets.QMenu(self.z_btn)
        self.z_actions = {}
        ag = QtGui.QActionGroup(menu)
        for z in V3.Z_SCALES:
            a = menu.addAction(f"Z × {z}" + ("  (true scale)" if z == 1 else "  (display only)"))
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, zz=z: self.set_zscale(zz))
            ag.addAction(a)
            self.z_actions[z] = a
        self.z_btn.setMenu(menu)
        # 1.9: Solid / Lines — the printed layers below the slider's layer as solid slabs or as tool-path lines
        self.solid_btn = self._tool("", "Solid or lines — the printed layers below the slider's layer as solid slabs "
                                        "of the bead width, or as tool-path lines (display only)", obj="wsSolid",
                                    text="Solid")
        self.solid_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.solid_btn.setAccessibleName("Solid or lines")
        smenu = QtWidgets.QMenu(self.solid_btn)
        sg = QtGui.QActionGroup(smenu)
        self.solid_actions = {}
        for on, txt in ((True, "Solid — the layers below as slabs of the bead width"),
                        (False, "Lines — the layers below as tool-path lines")):
            a = smenu.addAction(txt)
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, oo=on: self.set_solid(oo))
            sg.addAction(a)
            self.solid_actions[on] = a
        self.solid_btn.setMenu(smenu)
        add("buildup", [self.ghost_btn, self.solid_btn, self.z_btn])
        # 2D toggles
        self.opt_btns = {
            "below": self._tool("layers-2", "Show the layer below (dashed)", checkable=True),
            "removed": self._tool("scissors", "Show removed contours — not printed (narrower than the min trace)",
                                  checkable=True),
            "bead": self._tool("circle-dot", "Show bead width — paths at the printed line width, pillar Arcs as "
                                             "their discs", checkable=True),
            "order": self._tool("route", "Show print order — travel dashed, the visiting order numbered (the order "
                                         "the .lsp writes)", checkable=True),
            "ruler": self._tool("ruler", "Ruler — drag on the layer to measure (µm)", checkable=True),
            "cursor": self._tool("crosshair", "Cursor read-out (x, y µm)", checkable=True),
        }
        for name, b in self.opt_btns.items():
            b.toggled.connect(lambda on, nn=name: self._set_opt(nn, on))
        # v1.4 (R26): the overlay toggles say what they are — a small title before the icons (hidden in a narrow pane,
        # where the ⋯ menu names the group instead)
        self.overlay_title = QtWidgets.QLabel("Overlays")
        self.overlay_title.setProperty("role", "caption")
        self.overlay_title.setToolTip("What the Layer 2D view draws on top of the layer")
        self.overlay_title.setContentsMargins(4, 0, 4, 0)
        add("layer2d", [self.overlay_title, *self.opt_btns.values()])
        self.groups["layer2d"].title = "Overlays"
        # v1.0: Print — play the layer's deposition in print order (Layer 2D and the build-up)
        self.print_btn = self._tool("printer", "Print — play the layer as it is printed: the nozzle at one constant "
                                               "speed, beads at their width, the coverage map (P)", checkable=True,
                                    slot=self.set_print_mode)
        add("print", [self.print_btn])
        # misc
        self.fit_btn = self._tool("scan", "Fit view (Ctrl+0 · double-click the view)", slot=self.fit_view)
        self.legend_btn = self._tool("list", "Legend", checkable=True, slot=self._set_legend)
        self.png_btn = self._tool("image", "Save view as PNG…", slot=self.save_png_dialog)
        add("misc", [self.fit_btn, self.legend_btn, self.png_btn])

    def _tool_icons(self):
        for tb in (self.toolbar, self.toolbar3d):
            tb.set_theme(self.theme)
        for b in [*self.opt_btns.values(), self.ghost_btn, self.fit_btn, self.legend_btn, self.png_btn,
                  self.print_btn]:
            if getattr(b, "_icon_name", ""):
                b.setIcon(icon(b._icon_name, "text_2", theme=self.theme, active_role="text"))
        if self._compact:
            for m, b in self.mode_btns.items():
                b.setIcon(icon(MODE_ICONS[m], "text_muted", theme=self.theme, active_role="text"))

    # ================================================================ layout
    def _layout_stage(self):
        r = self.stage.rect()
        W, H = r.width(), r.height()
        mode = self._mode
        views = {"model": self.model_view, "build": self.build_view, "layer": self.layer_view}
        show = {"model": ["model"], "build": ["build"], "layer": ["layer"], "split": ["layer", "build"],
                "echem": []}[mode]
        if not self._has_model and self.pd is None:
            show = []
        for name, v in views.items():
            v.setVisible(name in show)
        self.divider.setVisible(False)
        if mode == "split" and show:
            half = (W - 1) // 2
            self.layer_view.setGeometry(0, 0, half, H)
            self.build_view.setGeometry(W - half, 0, half, H)
            self.divider.setGeometry(half, 0, W - 2 * half, H)
            self.divider.setVisible(True)
            self.divider.lower()
        elif show:
            views[show[0]].setGeometry(0, 0, W, H)
        self.empty.setGeometry(r)
        self.busy.relayout()
        # toolbars: one row at the top-left of their pane (what does not fit goes to "⋯"); the 2D plot starts below
        split = mode == "split" and bool(show)
        half = (W - 1) // 2
        avail = max(120, (half if split else W) - 24)
        self._compact_modes(self._toolbar_natural(text=True) > avail)
        ot = getattr(self, "overlay_title", None)
        if ot is not None:                              # v1.4 (R26): the title only where it costs no tool
            ot.setVisible(not self._compact)
            if not self._compact:
                self.toolbar.relayout(avail)
                if self.toolbar.overflow:
                    ot.setVisible(False)
        self.toolbar.relayout(avail)
        self.toolbar.move(12, 12)
        if self._echem is not None:                   # v1.3: the Echem tab fills the stage under the toolbar
            on = mode == "echem"
            self._echem.setVisible(on)
            if on:
                self.empty.setVisible(False)
                top = (self.toolbar.geometry().bottom() + 8) if self.toolbar.isVisible() else 0
                self._echem.setGeometry(0, top, W, max(0, H - top))
        self.toolbar.raise_()
        if split and self.toolbar3d.groups:
            self.toolbar3d.relayout(max(120, half - 24))
            self.toolbar3d.move(W - half + 12, 12)
            self.toolbar3d.raise_()
        else:
            self.toolbar3d.setVisible(False)
        # the print bar: under the toolbar of the pane that plays (Layer 2D; the build-up when it is alone)
        pb_on = self._print and self.pd is not None and mode in ("layer", "split", "build") and bool(show)
        self.printbar.setVisible(pb_on)
        if pb_on:
            pane_w = half if split else W
            x0 = 12
            y0 = (self.toolbar.geometry().bottom() + 8) if self.toolbar.isVisible() else 12
            self.printbar.fit(max(220, min(640, pane_w - 24)))       # v1.6 (G15): wraps when narrow
            self.printbar.move(x0, y0)
            self.printbar.raise_()
        top_2d = self.toolbar.height() + 18 if self.toolbar.isVisible() else 8
        if pb_on and mode in ("layer", "split"):
            top_2d = self.printbar.geometry().bottom() + 10
        self.layer_view.set_top_margin(top_2d)
        bars = [b.geometry() for b in (self.toolbar, self.toolbar3d, self.printbar) if b.isVisible()]
        # the busy card sits under the toolbars, centred; legends move below it where they would meet
        self.busy.top = max([b.bottom() for b in bars] or [0]) + 10
        self.busy.relayout()
        blocks = list(bars)
        if self.busy.isVisible():
            blocks.append(self.busy.card.geometry().translated(self.busy.pos()))
        for v in (self.layer_view, self.model_view, self.build_view):
            vg = v.geometry()
            # a pane's legend sits below whatever floats over that pane's right part (toolbars, the busy card)
            v.top_reserved = max([b.bottom() + 8 - vg.top() for b in blocks
                                  if b.right() > vg.left() + vg.width() * 0.45 and b.left() < vg.right()] or [0])
            chip = getattr(v, "chip", None)
            if chip is None:
                continue
            if hasattr(v, "layout_hud"):
                v.layout_hud()
            cg = QtCore.QRect(v.mapTo(self.stage, chip.pos()), chip.size()).adjusted(-8, -4, 8, 4)
            chip.setVisible(split and not any(cg.intersects(b) for b in blocks))
            if hasattr(v, "layout_hud"):
                v.layout_hud()
        for w in (self.busy, self.drop):
            if w.isVisible():
                w.raise_()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.drop.isVisible():
            self.drop.setGeometry(self.rect())

    def _toolbar_natural(self, text: bool = True) -> int:
        """Width of the main toolbar's groups in one row (the mode control with its text labels when `text`)."""
        tb = self.toolbar
        w = 2 * tb.pad
        for i, g in enumerate(tb.groups):
            gw = g.sizeHint().width()
            if g is self.groups["modes"] and text and self._compact:
                gw = self._modes_text_w
            ot = getattr(self, "overlay_title", None)
            if g is self.groups.get("layer2d") and ot is not None and not ot.isHidden():
                gw -= ot.sizeHint().width() + 2         # (the title never decides the compact modes)
            w += gw + (0 if i == 0 else 2 * tb.gap + 1)
        return w

    _compact = False
    _modes_text_w = 0

    def _compact_modes(self, on: bool):
        """Narrow panes: the mode control shows icons (the label stays in the tooltip)."""
        if not self._modes_text_w:
            self._modes_text_w = self.groups["modes"].sizeHint().width()
        if bool(on) == self._compact:
            return
        self._compact = bool(on)
        if getattr(self, "overlay_title", None) is not None:
            self.overlay_title.setVisible(not on)       # v1.4 (R26): the title gives way in a narrow pane
        for m, b in self.mode_btns.items():
            if on:
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                b.setIcon(icon(MODE_ICONS[m], "text_muted", theme=self.theme, active_role="text"))
                b.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
            else:
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        g = self.groups["modes"]
        for w in (g, *g.findChildren(QtWidgets.QFrame)):
            if w.layout() is not None:
                w.layout().invalidate()
            w.updateGeometry()

    def _tool_groups(self) -> list[str]:
        m = self._mode
        if m == "echem":
            return ["modes"]
        if not self._has_model and self.pd is None:
            return []
        groups = ["modes"]
        if m in ("model", "build", "split") and self.gl.ok:
            groups.append("camera")
        if m in ("build", "split") and self.gl.ok:
            groups.append("buildup")
        if m in ("layer", "split"):
            groups.append("layer2d")
        # v1.1 A4: the toolbar's printer (v1.0 Print) is gone — the navigator's labelled Watch it print is the one
        # control (key P); `print_btn` stays as its mirror for callers of v1.0
        groups.append("misc")
        return groups

    def _refresh_toolbar(self):
        has_plan = self.pd is not None
        for m, b in self.mode_btns.items():
            b.setEnabled(self._echem_on if m == "echem" else has_plan if m != "model" else self._has_model)
            b.blockSignals(True)
            b.setChecked(m == self._mode)
            b.blockSignals(False)
        names = self._tool_groups()
        self.print_btn.setEnabled(self.pd is not None and self.pd.n > 0)
        self.print_btn.setToolTip("Print — play the layer as it is printed: the nozzle at one constant speed, beads at "
                                  "their width, the coverage map (P)" if self.print_btn.isEnabled() else
                                  "Print needs a plan with layers")
        if self._mode == "split":
            main = [n for n in names if n not in ("camera", "buildup")]
            aux = [n for n in names if n in ("camera", "buildup")]
        else:
            main, aux = names, []
        self.toolbar.set_groups([self.groups[n] for n in main])
        self.toolbar3d.set_groups([self.groups[n] for n in aux])
        bv = self.build_view
        ghost_ok = (has_plan and self.gl.ok and getattr(bv, "bb", None) is not None
                    and getattr(bv, "bb").data.ghost is not None) if self.gl.ok else False
        self.ghost_btn.setEnabled(bool(ghost_ok) or not has_plan)
        self._layout_stage()

    # ================================================================ API
    def show_empty(self, kind: str = "stl"):
        """The empty state: 'stl' (no model) = a drop target + Open a model… + Generate a structure…; 'param'
        (Parametric, nothing generated yet) = Generate a structure… first, "or open a model…" second, no drop-target
        text.  Clears the model and the plan (the only call that drops the model)."""
        self.empty.set_kind(kind)
        self.nav.set_playing(False)
        self._print_off()
        self.pd = None
        self.md = None
        self._has_model = False
        self.layer_view.set_plan(None)
        if self.gl.ok:
            self.build_view.clear()
            self.model_view.clear()
        self.nav.setVisible(False)
        self.empty.setVisible(True)
        self.empty.raise_()
        if self._echem is not None:
            self._echem.set_design(None)
        if self._mode != "model":
            self._mode = "model"
            self.modeChanged.emit("model")
        self._refresh_toolbar()

    def show_model(self, mesh, *, face_mask=None, scale: float = 1.0, name: str = "", face_rgba=None, legend=None):
        """The model as loaded on the build plate (overhang faces in the fail colour, extents in µm × scale);
        switches to mode "model".  v1.1 (A7): `face_rgba` (one RGBA per face of `mesh`) + `legend` colour it instead —
        an optimized design's bodies, one colour each."""
        t0 = time.perf_counter()
        self.md = VD.model_data(mesh, face_mask, float(scale or 1.0), name or "")
        if face_rgba is not None:
            VD.apply_face_colors(self.md, mesh, face_rgba, float(scale or 1.0), legend)
        self._has_model = True
        if self.gl.ok:
            self.model_view.show_model(self.md)
        self.empty.setVisible(False)
        self.perf["show_model_s"] = time.perf_counter() - t0
        self.set_mode("model")
        self._refresh_toolbar()

    def show_plan(self, plan, statuses, *, ranges=(), mesh=None, explain=None, keep_layer: bool = False,
                  part_mesh=None):
        """A sliced / generated plan: enables build / layer / split, the navigator and the strip; layer 0 unless
        keep_layer; switches to "split" the first time a plan is shown (after clear_plan / show_empty).  1.9:
        `part_mesh` — the design's own mesh when `mesh` (the build-up view's ghost) is another, for the Echem tab's
        3-D inset (an optimizer design: the ghost is the original's skin, the inset shows the design)."""
        t0 = time.perf_counter()
        pd = VD.PlanData(plan, statuses or (), ranges or (), mesh=mesh, explain=explain)
        pd.part_mesh = part_mesh
        self.show_plan_data(pd, keep_layer=keep_layer, t0=t0)

    @staticmethod
    def _inset_mesh(pd):
        """1.9: the mesh the Echem tab's 3-D inset draws for `pd`: the design's own (`part_mesh`) when the plan was
        shown with one, else the ghost's (`mesh`)."""
        own = getattr(pd, "part_mesh", None)
        return own if own is not None else getattr(pd, "mesh", None)

    def show_plan_data(self, pd, *, keep_layer: bool = False, t0: Optional[float] = None):
        """`show_plan` of a `viewdata.PlanData` made beforehand (1.9: the inks of a multi-material plan,
        `inkplan.InkPlanData`, built off the GUI thread)."""
        t0 = time.perf_counter() if t0 is None else t0
        plan = pd.plan
        first = self.pd is None
        k_old = self._k
        self.nav.set_playing(False)
        self._explain_timer.stop()
        self.pd = pd
        self._print_reset_plan()
        self._keep_view = bool(keep_layer) and not first
        self.empty.setVisible(False)
        self.layer_view.set_plan(self.pd, keep_view=self._keep_view)
        self._build_stale = True
        self.nav.set_plan(self.pd)
        self.nav.setVisible(self._mode != "echem")
        if self._echem is not None:                   # v1.3: the Echem tab follows the plan on screen
            self._echem.set_design(plan, getattr(plan, "profile", None))
            self._echem.set_part_mesh(self._inset_mesh(pd), plan)         # 1.9 (E1): its 3D inset's model
        k = self.pd.clamp(k_old) if keep_layer else 0
        self._k = k
        self.perf["show_plan_s"] = time.perf_counter() - t0
        if first and self._mode not in ("split", "echem"):
            self.set_mode("split")
        else:
            self._ensure_build()
            self._refresh_toolbar()
        self._apply_layer(k, emit=True, force=True)
        self.perf["show_plan_total_s"] = time.perf_counter() - t0

    def set_inks(self, ink):
        """1.9 (C3): colour the plan on screen by the inks of `ink` (`inkplan.InkPlan`, e.g. the Z bands of a split on
        the single-ink plan) — the 2D deposits, the build-up, the strip and the legends; None = as before."""
        pd = self.pd
        if pd is None:
            return
        from . import inkplan as IP
        pd.ink = ink
        bb = getattr(pd, "_buildup", None)
        if bb is not None or self.gl.ok:
            data = pd.buildup().data
            pd._buildup = IP.InkBuildupBuffers(data, ink) if ink is not None else VD.BuildupBuffers(data)
            self._build_stale = True
        self.nav.strip.set_plan(pd)
        self.nav.set_layer(self._k)
        self.layer_view.redraw()
        if self._mode in ("build", "split") and self.gl.ok:
            self._ensure_build()
            self.build_view.set_layer(self._k, force=True)

    def set_split_enabled(self, on: bool, tip: str = ""):
        """1.9 (C3): offer Split here on the layer slider (`tip`: why it is greyed out)."""
        self.nav.set_split_enabled(on, tip)

    def clear_plan(self):
        """Back to the model (or empty) view; the navigator hides."""
        self.nav.set_playing(False)
        self._print_off()
        self._explain_timer.stop()
        self.pd = None
        self.layer_view.set_plan(None)
        if self.gl.ok:
            self.build_view.clear()
        self.nav.setVisible(False)
        if self._echem is not None:
            self._echem.set_design(None)
        if self._mode == "echem" and self._echem_on:   # v1.3: the Echem tab stays, empty
            self._refresh_toolbar()
            return
        if self._has_model:
            self.set_mode("model")
            self._refresh_toolbar()
        else:
            self.show_empty()

    def layer(self) -> int:
        return int(self._k)

    def set_layer(self, k: int):
        if self.pd is None:
            self._k = 0
            return
        self._apply_layer(int(k))

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str):
        if mode == "echem":                            # v1.3: only while switched on
            if not self._echem_on:
                return
            changed = mode != self._mode
            if self._print:
                self._print_off()
            self._mode = mode
            self.echem_page()
            self.nav.setVisible(False)
            self._refresh_toolbar()
            self._echem.raise_()
            self.toolbar.raise_()
            if changed:
                self.modeChanged.emit(mode)
            return
        if mode not in C.MODES:
            raise ValueError(f"mode must be one of {C.MODES + C.OPTIONAL_MODES} (got {mode!r})")
        if mode != "model" and self.pd is None:
            return
        if mode == "model" and not self._has_model and self.pd is not None:
            return
        changed = mode != self._mode
        self._mode = mode
        self.nav.setVisible(self.pd is not None)
        if mode in ("build", "split"):
            self._ensure_build()
        self._refresh_toolbar()
        if self.pd is not None:
            self._refresh_visible()
            if self._print and self._ptl is not None:
                self._print_apply()                    # the pane now on screen shows the playback position too
        if changed:
            self.modeChanged.emit(mode)

    def set_busy(self, text: Optional[str]):
        """A slim, non-blocking overlay on the viewport while a slice runs (None = off)."""
        self._busy = text
        self.busy.theme = self.theme
        self.busy.set_text(text)
        self._layout_stage()

    def set_theme(self, theme: str):
        """'dark' | 'light' — re-tints every view from the tokens."""
        T.palette(theme)
        self.theme = theme
        self.setStyleSheet(workspace_qss(theme))
        self.layer_view.set_theme(theme)
        self.model_view.set_theme(theme)
        self.build_view.set_theme(theme)
        self.nav.set_theme(theme)
        self.printbar.set_theme(theme)
        self.empty.set_theme(theme)
        self.busy.theme = theme
        self.busy.update()
        self.drop.theme = theme
        if self._echem is not None:
            self._echem.set_theme(theme)
        self._tool_icons()
        if getattr(self, "_print", False) and self._ptl is not None:     # the playback re-tinted at its position
            s, k = self._ps, self._pk
            self._pk = -1
            self._print_load(k)
            self._ps = min(s, self._ptl.total)
            self._print_apply()
        self.update()

    def grab_png(self, mode: Optional[str] = None, size=None) -> bytes:
        """PNG bytes of a view — `mode` (default: the one on screen; split = the two panes side by side, without the
        floating toolbars), `size` = (w, h) px of the picture (the view is laid out at that size for the capture,
        then restored).  Another mode than the one on screen is shown for the capture and switched back (no
        modeChanged)."""
        target_mode = mode or self._mode
        if target_mode == "echem" and self._echem_on:   # v1.3: the Echem tab as laid out (or at `size`)
            page = self.echem_page()
            QtWidgets.QApplication.processEvents()
            if size is not None:
                geo = page.geometry()
                page.resize(int(size[0]), int(size[1]))
                QtWidgets.QApplication.processEvents()
                pm = page.grab()
                page.setGeometry(geo)
            else:
                pm = page.grab()
            ba = QtCore.QByteArray()
            buf = QtCore.QBuffer(ba)
            buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
            pm.save(buf, "PNG")
            buf.close()
            return bytes(ba.data())
        if target_mode not in C.MODES:
            raise ValueError(f"mode must be one of {C.MODES} (got {target_mode!r})")
        old_mode = self._mode
        switched = False
        if target_mode != old_mode:
            if (target_mode != "model" and self.pd is None) or (target_mode == "model" and not self._has_model):
                raise ValueError(f"nothing to show in mode {target_mode!r}")
            self.blockSignals(True)
            try:
                self.set_mode(target_mode)
            finally:
                self.blockSignals(False)
            switched = True
        widget = {"model": self.model_view, "build": self.build_view, "layer": self.layer_view}.get(target_mode)
        try:
            if target_mode == "split":
                geo = (self.layer_view.geometry(), self.build_view.geometry())
                if size is not None:
                    w, h = int(size[0]), int(size[1])
                else:
                    w, h = self.stage.width(), self.stage.height()
                half = (w - 1) // 2
                self.layer_view.setGeometry(0, 0, half, h)
                self.build_view.setGeometry(w - half, 0, half, h)
                QtWidgets.QApplication.processEvents()
                img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGB32)
                img.fill(QtGui.QColor(T.palette(self.theme)["border"][:7]))
                p = QtGui.QPainter(img)
                p.drawPixmap(0, 0, self.layer_view.grab())
                p.drawPixmap(w - half, 0, self.build_view.grab())
                p.end()
                self.layer_view.setGeometry(geo[0])
                self.build_view.setGeometry(geo[1])
                pm = QtGui.QPixmap.fromImage(img)
            elif size is not None:
                w, h = int(size[0]), int(size[1])
                geo = widget.geometry()
                widget.setGeometry(geo.x(), geo.y(), w, h)
                QtWidgets.QApplication.processEvents()
                pm = widget.grab()
                widget.setGeometry(geo)
            else:
                QtWidgets.QApplication.processEvents()
                pm = widget.grab()
        finally:
            if switched:
                self.blockSignals(True)
                try:
                    self.set_mode(old_mode)
                finally:
                    self.blockSignals(False)
            self._layout_stage()
        ba = QtCore.QByteArray()
        buf = QtCore.QBuffer(ba)
        buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        pm.save(buf, "PNG")
        buf.close()
        return bytes(ba.data())

    def _model_clicked(self, x: float, y: float) -> None:
        """1.9 (C4): a click in the model view → `modelClicked(x, y, camera)` (the camera's numbers, `pick.view_camera`:
        the window casts the ray in Python, no GL needed)."""
        from .pick import view_camera
        try:
            cam = view_camera(self.model_view)
        except Exception:
            log.debug("model view camera", exc_info=True)
            return
        self.modelClicked.emit(float(x), float(y), cam)

    # ================================================================ teardown
    def shutdown(self) -> None:
        """The workspace's teardown, from its window's close: timers stop, the coverage pool ends, the Echem page
        shuts down, then every 2D plot is closed while its scene and the application live (`view2d.close_plots`).
        Safe to call twice."""
        from shiboken6 import isValid
        if not isValid(self):
            return
        for t in (self._ptimer, self._cov_timer, self._cov_poll, self._explain_timer):
            t.stop()
        stop = getattr(self.build_view, "shutdown_solid", None)    # 1.9: the solid's build is cancelled and joined
        if callable(stop):
            stop()
        self._pplaying = False
        if self._cov_pool is not None:
            self._cov_pool.shutdown(wait=False, cancel_futures=True)
            self._cov_pool = None
        self._cov_future = None
        if self._echem is not None:
            self._echem.shutdown()
        from .view2d import close_plots
        close_plots(self)

    # ================================================================ v1.3: the Echem tab
    def echem_enabled(self) -> bool:
        return bool(self._echem_on)

    def echem_page(self):
        """The Echem tab's page (`gui.echem_page.EchemPage`), made on first use; it follows the plan on screen."""
        if self._echem is None:
            from .echem_page import EchemPage
            self._echem = EchemPage(self.stage, gl=self.gl.ok, theme=self.theme)
            self._echem.setVisible(False)
            if self.pd is not None:
                self._echem.set_design(self.pd.plan, getattr(self.pd.plan, "profile", None))
                self._echem.set_part_mesh(self._inset_mesh(self.pd), self.pd.plan)   # 1.9 (E1)
        return self._echem

    def set_echem_enabled(self, on: bool):
        """Show / hide the Echem mode (button and key 5).  Off while on Echem: back to the plan's views (or the
        model, or the empty state)."""
        on = bool(on)
        if on == self._echem_on:
            return
        self._echem_on = on
        self.mode_btns["echem"].setVisible(on)
        n = len(C.MODES) + 1 + C.OPTIONAL_MODES.index("echem")
        self._sc[f"mode{n}"].setEnabled(on)
        self._modes_text_w = 0
        if on:
            self.echem_page()
        elif self._mode == "echem":
            if self.pd is not None:
                self.set_mode("split" if self.gl.ok else "layer")
            elif self._has_model:
                self.set_mode("model")
            else:
                self._mode = "model"
                self.modeChanged.emit("model")
                self.empty.setVisible(True)
        self._refresh_toolbar()

    # ================================================================ layers
    def _nav_layer(self, k: int):
        self._apply_layer(int(k))

    def step(self, d: int):
        if self.pd is not None:
            self._apply_layer(self._k + int(d))

    def first_layer(self):
        if self.pd is not None:
            self._apply_layer(0)

    def last_layer(self):
        if self.pd is not None:
            self._apply_layer(self.pd.n - 1)

    def prev_failure(self):
        self.nav.prev_failure()

    def next_failure(self):
        self.nav.next_failure()

    def toggle_play(self):
        if self.pd is not None:
            self.nav.toggle_play()

    def _apply_layer(self, k: int, emit: bool = True, force: bool = False):
        pd = self.pd
        if pd is None:
            return
        k = pd.clamp(k)
        changed = k != self._k
        if not changed and not force:
            return
        t0 = time.perf_counter()
        self._k = k
        self.nav.set_layer(k)
        self._layer_stale = self._build_stale_layer = True
        self._refresh_visible()
        self.perf["set_layer_ms"] = (time.perf_counter() - t0) * 1000.0
        if emit and (changed or force):
            self.layerChanged.emit(k)

    def _refresh_visible(self):
        """Draw layer k in the views on screen (the hidden ones catch up when shown)."""
        pd = self.pd
        if pd is None:
            return
        k = self._k
        mode = self._mode
        hit, ex = pd.explain_cached(k)
        if mode in ("layer", "split"):
            if self.layer_view.pd is not pd:
                self.layer_view.set_plan(pd, keep_view=bool(getattr(self, "_keep_view", False)))
            if self.layer_view.k != k or self._layer_stale:
                self.layer_view.set_layer(k)
                self._layer_stale = False
            if hit:
                self.layer_view.set_explain(ex)
        if mode in ("build", "split") and self.gl.ok:
            self._ensure_build()
            self.build_view.set_layer(k)
            spots = self._spots(ex) if hit else []
            self.build_view.set_spots(spots)
        if self._print and self._pk != k:
            self._print_load(k)
        if pd.wants_explain(k) and not hit:
            self._explain_timer.start(0 if not self.nav.playing and self._explain_now else EXPLAIN_DELAY_MS)

    _explain_now = False

    @staticmethod
    def _spots(ex: Optional[dict]) -> list:
        if not ex or not isinstance(ex, dict) or ex.get("ex") is None:
            return []
        from ..preview.explain_view import ordered_spots
        return ordered_spots(ex["ex"])

    def _fetch_explain(self):
        pd = self.pd
        if pd is None:
            return
        if self.nav.playing:                       # Play draws deposits only; the explanation follows on Pause
            return
        k = self._k
        t0 = time.perf_counter()
        ex = pd.explain(k)
        self.perf["explain_ms"] = (time.perf_counter() - t0) * 1000.0
        if k != self._k:
            return
        if self._mode in ("layer", "split"):
            self.layer_view.set_explain(ex)
        if self._mode in ("build", "split") and self.gl.ok:
            self.build_view.set_spots(self._spots(ex))

    def _play_toggled(self, on: bool):
        if not on and self.pd is not None:
            self._refresh_visible()

    def _ensure_build(self):
        if self.pd is None or not self.gl.ok:
            return
        if self._build_stale or self.build_view.pd is not self.pd:
            t0 = time.perf_counter()
            keep = bool(getattr(self, "_keep_view", False)) and self.build_view.pd is not None
            self.build_view.solid_on = bool(self._solid)        # 1.9: Solid builds its mesh as the plan arrives
            self.build_view.set_plan(self.pd, keep_camera=keep)
            self.build_view.set_ghost(self.ghost_btn.isChecked())
            self.build_view.set_zscale(self._zscale, refit=not (keep and not self.build_view._auto_fit))
            self._build_stale = False
            self.perf["buildup_s"] = time.perf_counter() - t0
            bb = self.build_view.bb
            self.ghost_btn.setEnabled(bb is not None and bb.data.ghost is not None)

    # ================================================================ print playback (v1.0)
    def _space(self):
        if self._print and self.pd is not None:
            self.print_play()
        else:
            self.toggle_play()

    def print_mode(self) -> bool:
        return bool(self._print)

    def set_print_mode(self, on: bool):
        """Print mode (Layer 2D and the build-up): layer k's deposition sequence plays with the nozzle marker at one
        constant on-screen speed; beads appear at their width, drops as discs, travel dashed; the coverage overlay and
        its chip on top."""
        on = bool(on) and self.pd is not None and self.pd.n > 0
        if self.print_btn.isChecked() != on:
            self.print_btn.blockSignals(True)
            self.print_btn.setChecked(on)
            self.print_btn.blockSignals(False)
        if on == self._print:
            return
        self._print = on
        if on:
            self.printModeChanged.emit(True)
            if self._mode in ("model", "echem"):
                self.set_mode("split" if self.gl.ok else "layer")    # v1.1 A4: the deposits next to the build-up
            self.layer_view.set_print_mode(True)
            self._pk = -1
            self._pseg = None
            self._print_range_ui()
            self._print_load(self._k)
            self._print_set_speed_ui()
            self.nav.set_watching(True)
            self._esc(True)
        else:
            self._print_off()
        self._refresh_toolbar()

    def _print_off(self):
        self._ptimer.stop()
        self._pplaying = False
        self.printbar.set_playing(False)
        self.nav.set_watching(False)
        self._esc(False)
        self._pseg = None
        was = self._print
        self._print = False
        if was:
            self.printModeChanged.emit(False)
        self._ptl = None
        self._pk = -1
        if self.print_btn.isChecked():
            self.print_btn.blockSignals(True)
            self.print_btn.setChecked(False)
            self.print_btn.blockSignals(False)
        if was or self.layer_view.print_on:
            self.layer_view.set_print_mode(False)
        if self.gl.ok and hasattr(self.build_view, "set_partial") and getattr(self.build_view, "_partial", None) \
                is not None:
            self.build_view.set_partial(None)
        self.printbar.setVisible(False)

    def _print_reset_plan(self):
        """A new plan: its sequences and coverage are its own (the print mode stays on for a plan with layers)."""
        self._seq_cache.clear()
        self._cov_cache.clear()
        self._sig_cache.clear()
        self._tot_cache.clear()
        self._pk = -1
        self._pend = None
        self._pseg = None
        if self._print and (self.pd is None or self.pd.n == 0):
            self._print_off()
        elif self._print:
            self._print_range_ui()

    def _sequence(self, k: int):
        from . import playback as PB
        hit = self._seq_cache.get(k)
        if hit is None:
            try:
                hit = PB.sequence(self.pd.plan, k, self.pd)
            except Exception as exc:                      # display only: never raised out of a layer change
                log.warning("print sequence of layer %s failed: %s", k, exc, exc_info=True)
                hit = ([], "", f"{exc.__class__.__name__}: {exc}")
            self._seq_cache[k] = hit
            while len(self._seq_cache) > 96:
                self._seq_cache.pop(next(iter(self._seq_cache)))
        return hit

    BELOW_MAX = 40                                         # layers below drawn in the cumulative view (nearest)

    def _print_load(self, k: int):
        from . import playback as PB
        if self.pd is None or self.pd.n == 0:
            return
        k = self.pd.clamp(k)
        strokes, src, err = self._sequence(k)
        self._ptl = PB.Timeline(strokes)
        self._psource, self._perror = src, err
        self._pk = k
        below = []
        if self._pbelow_on:
            for j in range(max(0, k - self.BELOW_MAX), k):
                below.append(self._sequence(j)[0])
        # while the layer navigator plays, each layer shows printed in full; otherwise it starts at the beginning
        self._ps = self._ptl.total if self.nav.playing else 0.0
        self.layer_view.set_print_timeline(self._ptl, below, self._print_caption())
        self._print_apply()
        cv = self._cov_cache.get(k)
        self.layer_view.set_coverage(cv if cv is not None else PB.CoverageView(False, reason="coverage: computing…"),
                                     self._pcov_on)
        if cv is None:
            self._cov_timer.start()
        self.printbar.speed.setText(f"× {self._pspeed:g}")

    def _fetch_coverage(self):
        """The layer's coverage in a worker thread (layer_coverage takes ~0.05–0.5 s); applied when it is still the
        layer on screen."""
        from concurrent.futures import ThreadPoolExecutor
        from . import playback as PB
        if not self._print or self.pd is None or self._pk < 0:
            return
        k, plan = self._pk, self.pd.plan
        if self._cov_pool is None:
            self._cov_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ajslice-coverage")
        t0 = time.perf_counter()
        self._cov_future = (k, plan, t0, self._cov_pool.submit(PB.coverage, plan, k))
        self._cov_poll.start()

    def _poll_coverage(self):
        job = self._cov_future
        if job is None:
            self._cov_poll.stop()
            return
        k, plan, t0, fut = job
        if not fut.done():
            return
        self._cov_poll.stop()
        self._cov_future = None
        if self.pd is None or self.pd.plan is not plan:
            return                                      # another plan since: dropped
        try:
            cv = fut.result()
        except Exception as exc:                        # display only
            from . import playback as PB
            cv = PB.CoverageView(False, reason=f"coverage failed ({exc.__class__.__name__}: {exc})")
        self.perf["coverage_ms"] = (time.perf_counter() - t0) * 1000.0
        self._cov_cache[k] = cv
        if self._print and k == self._pk:
            self.layer_view.set_coverage(cv, self._pcov_on)

    def coverage_now(self):
        """The coverage of the layer on screen, computed here and shown at once (tests, headless screenshots)."""
        from . import playback as PB
        if not self._print or self.pd is None or self._pk < 0:
            return None
        self._cov_timer.stop()
        cv = self._cov_cache.get(self._pk) or PB.coverage(self.pd.plan, self._pk)
        self._cov_cache[self._pk] = cv
        self.layer_view.set_coverage(cv, self._pcov_on)
        return cv

    def _print_caption(self) -> list:
        tl = self._ptl
        if tl is None:
            return []
        done = tl.features_done(self._ps)
        segs = [(f"print: feature {done:,} of {tl.n_features:,} · × {self._pspeed:g}", "accent")]
        if self._psource and self._psource != "preview.coverage.deposition_sequence":
            segs.append((" · approximate bead widths (no coverage model in this build)", "body"))
        if self._perror:
            segs.append((f" · coverage model failed: {self._perror}", "warn"))
        return segs

    def _print_apply(self):
        """Draw the playback position everywhere it shows: the 2D view, the build-up, the bar."""
        tl = self._ptl
        if tl is None:
            return
        self.layer_view.set_print_s(self._ps)
        self.layer_view.set_print_caption(self._print_caption())
        if self.gl.ok and hasattr(self.build_view, "set_partial") and self._mode in ("build", "split"):
            self.build_view.set_partial(self._partial_segments(), self._marker3d())
        frac = 0.0 if tl.total <= 0 else self._ps / tl.total
        sl = self.printbar.slider
        if not sl.isSliderDown():
            sl.blockSignals(True)
            sl.setValue(int(round(1000 * frac)))
            sl.blockSignals(False)
        self.printbar.readout.setText(f"{tl.features_done(self._ps):,} / {tl.n_features:,}")
        self.printbar.readout.setToolTip("Features printed on this layer / features on this layer")

    @staticmethod
    def _seg_pairs(pts, z: float):
        if pts is None or len(pts) < 2:
            return None
        a = np.column_stack([pts[:-1], np.full(len(pts) - 1, z)])
        b = np.column_stack([pts[1:], np.full(len(pts) - 1, z)])
        return np.stack([a, b], axis=1).reshape(-1, 3).astype(np.float32)

    def _partial_segments(self):
        """The printed part of layer k as GL_LINES vertices (µm, at the layer's height) — the build-up's layer k.
        v1.1 A4: incremental — the finished strokes of this layer are converted once and appended to (a frame adds
        only what was printed since the last one), the stroke in progress is the only part made per frame."""
        tl = self._ptl
        bb = getattr(self.build_view, "bb", None)
        if tl is None or bb is None:
            return None
        z = VD.layer_z_um(bb.data, self._pk)
        n = tl.done_count(self._ps)
        c = self._pseg
        if c is None or c[0] is not tl or c[1] > n or c[3] != z:
            c = (tl, 0, np.zeros((0, 3), dtype=np.float32), z)
        if n > c[1]:
            new = []
            for st in tl.strokes[c[1]:n]:
                if st.kind == "path":
                    seg = self._seg_pairs(st.pts, z)
                elif st.kind == "drop":
                    seg = self._seg_pairs(self._ring(st), z)
                else:
                    seg = None
                if seg is not None:
                    new.append(seg)
            done = np.vstack([c[2]] + new) if new else c[2]
            c = (tl, n, done, z)
        self._pseg = c
        i, part = tl.partial(self._ps)
        if part is not None and i >= 0 and tl.strokes[i].kind == "path":
            seg = self._seg_pairs(part, z)
            if seg is not None:
                return np.vstack([c[2], seg])
        return c[2]

    @staticmethod
    def _ring(st):
        r = st.width_um / 2.0
        t = np.linspace(0, 2 * np.pi, 17)
        return np.column_stack([st.pts[0, 0] + r * np.cos(t), st.pts[0, 1] + r * np.sin(t)])

    def _marker3d(self):
        tl = self._ptl
        bb = getattr(self.build_view, "bb", None)
        if tl is None or bb is None:
            return None
        m = tl.marker(self._ps)
        return None if m is None else (m[0], m[1], VD.layer_z_um(bb.data, self._pk))

    def print_play(self, on: Optional[bool] = None):
        """Play / pause the print — v1.1 A4: layer after layer up to the chosen layer (at the end of the range: it
        starts again from the beginning of the layer on screen)."""
        if not self._print or self._ptl is None:
            return
        on = (not self._pplaying) if on is None else bool(on)
        if on and self._ps >= self._ptl.total - 1e-9 and self._next_watch_layer(self._pk) is None:
            self._ps = 0.0
            self._print_apply()
        self._pplaying = on
        self.printbar.set_playing(on)
        if on:
            self.nav.set_playing(False)
            self._plast = time.monotonic()
            self._ptimer.start()
        else:
            self._ptimer.stop()
            self._plast = None

    # ---------------------------------------------------------------- v1.1 A4: Watch it print
    def watch(self, on: bool = True):
        """▶ Watch it print (the navigator's button, key P): the print mode on, playing from the layer on screen up
        the stack (to the chosen layer); off = stop."""
        if not on:
            self.stop_watch()
            return
        if self.pd is None or self.pd.n == 0:
            self.nav.set_watching(False)
            return
        self.set_print_mode(True)
        if self._print:
            self.setFocus(Qt.FocusReason.OtherFocusReason)     # Space / Esc reach the playback
            self.print_play(True)

    def toggle_watch(self):
        self.watch(not self._print)

    def stop_watch(self):
        """Esc / the bar's ✕ / the navigator's Stop watching: the playback ends, the layer stays on screen."""
        if self._print:
            self.set_print_mode(False)

    def _esc(self, on: bool):
        sc = getattr(self, "_sc", {}).get("esc")
        if sc is not None:
            sc.setEnabled(bool(on) and getattr(self, "_esc_allowed", True))

    def set_escape_enabled(self, on: bool):
        """The shell turns the workspace's Esc off while its own Esc (Cancel slicing) is live — never two Esc."""
        self._esc_allowed = bool(on)
        self._esc(self._print)

    def watch_end(self) -> int:
        n = self.pd.n if self.pd is not None else 0
        return int(min(max(self._pend if self._pend is not None else n - 1, 0), max(n - 1, 0)))

    def set_watch_end(self, k: int):
        """Play up to layer k (a chosen range: the layer on screen … k)."""
        if self.pd is None:
            return
        self._pend = int(self.pd.clamp(int(k)))
        self._print_range_ui()

    def set_skip_repeats(self, on: bool):
        self._pskip = bool(on)
        if self.printbar.skip.isChecked() != self._pskip:
            self.printbar.skip.blockSignals(True)
            self.printbar.skip.setChecked(self._pskip)
            self.printbar.skip.blockSignals(False)

    def _print_range_ui(self):
        sb = self.printbar.end
        n = self.pd.n if self.pd is not None else 0
        sb.blockSignals(True)
        sb.setRange(0, max(n - 1, 0))
        sb.setValue(self.watch_end())
        sb.blockSignals(False)
        self.set_skip_repeats(self._pskip)

    def _layer_total(self, k: int) -> float:
        """The length of layer k's timeline (µm) — from its cached sequence."""
        hit = self._tot_cache.get(k)
        if hit is None:
            from . import playback as PB
            hit = float(PB.Timeline(self._sequence(k)[0]).total)
            self._tot_cache[k] = hit
        return hit

    def _layer_sig(self, k: int) -> int:
        hit = self._sig_cache.get(k)
        if hit is None:
            from . import playback as PB
            hit = PB.layer_signature(self._sequence(k)[0])
            self._sig_cache[k] = hit
        return hit

    def _next_watch_layer(self, k: int) -> Optional[int]:
        """The layer the playback goes to after layer k: k + 1, or — skip repeated layers — the first layer after the
        run of layers identical to k; None at the end of the range (a run that reaches the end jumps to its end)."""
        end = self.watch_end()
        if self.pd is None or k >= end:
            return None
        n = k + 1
        if self._pskip:
            sig = self._layer_sig(k)
            j = n
            while j <= end and j - n < 2000 and self._layer_sig(j) == sig:
                j += 1
            if j > n:                                   # j: the first layer that differs (end + 1: the run reaches the end)
                return j if j <= end else end
        return n

    def _print_timer(self):
        """The shared clock (one per playback): the ticks due since the last frame, by wall time — a slow frame moves
        the marker further next time (frames drop; the speed and the 2D / 3D sync hold)."""
        from . import playback as PB
        now = time.monotonic()
        n = PB.ticks_due(now - self._plast, PB.TICK_MS) if self._plast is not None else 1
        self._plast = now
        if n > 1:
            self.frames_dropped += n - 1
        self._print_tick(n)

    def save_video_dialog(self):
        """Save as video… (the print bar): the sheet over the window (or over the workspace alone); a written file is
        announced like Save view as PNG (`viewSaved`)."""
        if self.pd is None or self.pd.n == 0:
            return None
        from .video import make_video_sheet
        self.print_play(False)
        sh = getattr(self, "_video_sheet", None)
        if sh is None or getattr(sh, "_pd", None) is not self.pd:
            if sh is not None:
                sh.close_sheet()
                sh.deleteLater()
            w = self.window()
            host = w.centralWidget() if isinstance(w, QtWidgets.QMainWindow) and w.centralWidget() is not None \
                else self
            sh = make_video_sheet(self, host)
            sh._pd = self.pd
            sh.saved.connect(self.viewSaved)
            self._video_sheet = sh
        else:
            sh._changed()
        sh.open_sheet()
        return sh

    def print_step_layer(self):
        """Step one layer: the rest of this layer printed, the next one (skip repeats applies) at its start, paused."""
        if not self._print or self._ptl is None:
            return
        self.print_play(False)
        nxt = self._next_watch_layer(self._pk)
        if nxt is None:
            self._ps = self._ptl.total
            self._print_apply()
            return
        self.layers_skipped += max(0, nxt - self._pk - 1)
        self._apply_layer(nxt)

    def print_step(self):
        """Step one feature: to the end of the next printed feature (paused)."""
        if not self._print or self._ptl is None:
            return
        self.print_play(False)
        self._ps = self._ptl.next_feature_end(self._ps)
        self._print_apply()

    def print_seek(self, frac: float):
        """Scrub: the position as a fraction of the layer's print (0 … 1)."""
        if not self._print or self._ptl is None:
            return
        self._ps = max(0.0, min(1.0, float(frac))) * self._ptl.total
        self._print_apply()

    def set_print_speed(self, mult: float):
        from . import playback as PB
        self._pspeed = PB.nearest_speed(mult)
        self._print_set_speed_ui()
        self._print_apply()

    def _print_set_speed_ui(self):
        self.printbar.speed.setText(f"× {self._pspeed:g}")
        for v, a in self.printbar.speed_actions.items():
            a.setChecked(abs(v - self._pspeed) < 1e-9)

    def set_print_below(self, on: bool):
        self._pbelow_on = bool(on)
        if self.printbar.below.isChecked() != self._pbelow_on:
            self.printbar.below.setChecked(self._pbelow_on)
        if self._print:
            s = self._ps
            self._pk = -1
            self._print_load(self._k)
            self._ps = min(s, self._ptl.total if self._ptl else 0.0)
            self._print_apply()

    def set_print_coverage(self, on: bool):
        self._pcov_on = bool(on)
        if self.printbar.cov.isChecked() != self._pcov_on:
            self.printbar.cov.setChecked(self._pcov_on)
        if self._print and self._pk in self._cov_cache:
            self.layer_view.set_coverage(self._cov_cache[self._pk], self._pcov_on)

    def um_per_px(self) -> float:
        """The 2D view's scale (µm per screen pixel) — the playback's constant on-screen speed is in pixels."""
        vb = self.layer_view.vb
        w = max(1.0, float(vb.width()))
        r = vb.viewRect()
        if r.width() > 0:
            return float(r.width()) / w
        x0, x1, _, _ = self.pd.bounds_um if self.pd is not None else (0.0, 1000.0, 0.0, 0.0)
        return max(1e-6, (x1 - x0) / w)

    def _print_tick(self, n: int = 1):
        """`n` ticks: the marker moves n × the SAME distance (one constant on-screen speed × the multiplier).  v1.1 A4:
        at the end of a layer the playback goes on with the next one (to the chosen layer; runs of identical layers
        skipped), the distance left over carried into it — one clock for the 2D view and the 3D build-up."""
        from . import playback as PB
        tl = self._ptl
        if tl is None or not self._pplaying:
            self._ptimer.stop()
            return
        ds = PB.step_um(self.um_per_px(), self._pspeed) * max(1, int(n))
        s = self._ps + ds
        self.ticks += 1
        k, total = self._pk, tl.total
        while s >= total - 1e-9:                        # the layers this tick finishes: measured, not drawn
            nxt = self._next_watch_layer(k)
            if nxt is None:
                break
            s -= total
            self.layers_skipped += max(0, nxt - k - 1)
            k, total = nxt, self._layer_total(nxt)
        if k != self._pk:
            self._apply_layer(k)                        # ONE layer change per frame: 2D + 3D + navigator together
            tl = self._ptl
            if tl is None:
                return
        self._ps = min(tl.total, max(0.0, s))
        self.tick_log.append((self._ps, tl.marker(self._ps)))
        if len(self.tick_log) > 4096:
            del self.tick_log[:2048]
        self._print_apply()
        if self._ps >= tl.total - 1e-9 and self._next_watch_layer(self._pk) is None:
            self.print_play(False)

    def print_state(self) -> dict:
        """The playback as data (tests, the shell): layer, position, total, features, marker, speed, source, coverage."""
        tl = self._ptl
        cv = self._cov_cache.get(self._pk)
        return dict(on=self._print, k=self._pk, s_um=self._ps, total_um=tl.total if tl else 0.0,
                    features_done=tl.features_done(self._ps) if tl else 0, n_features=tl.n_features if tl else 0,
                    marker=tl.marker(self._ps) if tl else None, playing=self._pplaying, speed=self._pspeed,
                    source=self._psource, below=self._pbelow_on, end=self.watch_end() if self.pd is not None else 0,
                    skip=self._pskip, frames_dropped=self.frames_dropped, layers_skipped=self.layers_skipped,
                    layer_2d=getattr(self.layer_view, "k", None),
                    layer_3d=getattr(self.build_view, "k", None) if self.gl.ok else None,
                    painted_3d=getattr(self.build_view, "painted_k", None) if self.gl.ok else None,
                    coverage=None if cv is None else dict(available=cv.available, coverage=cv.coverage,
                                                          largest_gap_um=cv.largest_gap_um, chip=cv.chip()),
                    order=[(st.kind, st.feature_id) for st in tl.strokes] if tl else [])

    # ================================================================ v1.0: detail
    def set_detail(self, on: bool):
        """Engineering detail (the shell's ⋯ menu): every view caption shows all its lines; off = the first line, the
        rest behind "+N" (a click expands it)."""
        V3.CAPTION_DETAIL["on"] = bool(on)
        for v in (self.layer_view, self.model_view, self.build_view):
            if hasattr(v, "layout_hud"):
                v.layout_hud()

    # ================================================================ GL failure
    def _on_gl_failed(self, reason: str):
        """A 3D view's GL calls raised (or it never got a context): both 3D panes become the fallback message,
        the 2D layer view keeps working; logged, never raised."""
        if not self.gl.ok:
            return
        log.warning("switching the 3D views off: %s", reason)
        self.gl = V3.GLStatus(False, reason)
        old = (self.model_view, self.build_view)
        self.model_view = V3.GLFallback("Model", reason, self.stage)
        self.build_view = V3.GLFallback("Build-up 3D", reason, self.stage)
        for v in old:
            try:
                stop = getattr(v, "shutdown_solid", None)     # 1.9: its solid's build stops (never waited for here)
                if callable(stop):
                    stop(0.0)
                v.setVisible(False)
                sig = getattr(v, "glFailed", None)
                if sig is not None:
                    sig.disconnect(self._on_gl_failed)
                v.deleteLater()
            except Exception:                         # the old widget may be half broken; never raise here
                log.debug("could not retire a failed GL view", exc_info=True)
        for v in (self.model_view, self.build_view):
            v.set_theme(self.theme)
        self._refresh_toolbar()
        self.toolbar.raise_()

    # ================================================================ tools
    def set_camera(self, preset: str):
        if preset not in C.CAMERAS:
            raise ValueError(f"camera must be one of {C.CAMERAS}")
        if not self.gl.ok:
            return
        for v in self._gl_views_on_screen():
            v.set_camera(preset, fit=True)

    def _gl_views_on_screen(self) -> list:
        if not self.gl.ok:
            return []
        m = self._mode
        out = []
        if m == "model":
            out.append(self.model_view)
        if m in ("build", "split"):
            out.append(self.build_view)
        return out

    def fit_view(self):
        """Fit the views on screen (Ctrl+0 / double-click)."""
        for v in self._gl_views_on_screen():
            v.fit()
        if self._mode in ("layer", "split"):
            self.layer_view.fit()

    def _set_opt(self, name: str, on: bool):
        self.layer_view.set_option(name, on)
        self._save_setting(f"opt_{name}", bool(on))

    def set_option(self, name: str, on: bool):
        """A 2D view option ('below' | 'removed' | 'bead' | 'order' | 'ruler' | 'cursor') — the toolbar toggles."""
        self.opt_btns[name].setChecked(bool(on))

    def _set_ghost(self, on: bool):
        if self.gl.ok:
            self.build_view.set_ghost(on)
        self._save_setting("ghost", bool(on))

    _solid = True

    def set_solid(self, on: bool):
        """1.9: the Solid / Lines switch of the build-up: the printed layers below the slider's layer as solid slabs of
        the bead width (one mesh per plan, built in the background) or as tool-path lines.  Saved like the view's other
        choices."""
        on = bool(on)
        self._solid = on
        self.solid_btn.setText("Solid" if on else "Lines")
        for oo, a in self.solid_actions.items():
            a.setChecked(oo == on)
        if self.gl.ok and hasattr(self.build_view, "set_solid"):
            self.build_view.set_solid(on)
        self._save_setting("solid", on)

    _zscale = 1

    def set_zscale(self, z: int):
        z = int(z) if int(z) in V3.Z_SCALES else 1
        self._zscale = z
        self.z_btn.setText(f"Z ×{z}")
        for zz, a in self.z_actions.items():
            a.setChecked(zz == z)
        if self.gl.ok and self.build_view.bb is not None:
            self.build_view.set_zscale(z, refit=True)
        self._save_setting("zscale", z)

    def _set_legend(self, on: bool):
        self._legend_on = bool(on)
        for v in (self.layer_view, self.model_view, self.build_view):
            leg = getattr(v, "legend", None)
            if leg is not None:
                leg.set_shown(bool(on))
                if hasattr(v, "layout_hud"):
                    v.layout_hud()
        self._save_setting("legend", bool(on))

    def save_png_dialog(self) -> Optional[str]:
        """Save view as PNG… (a save dialog; writes only where the user chooses).  Emits `viewSaved(path)` once the
        file is written; nothing on cancel; a failed write is logged and said in the workspace (a notice card), and
        nothing is emitted."""
        name = "view"
        if self.pd is not None:
            name = f"{self.pd.plan.name}_{self._mode}_k{self._k:04d}"
        elif self.md is not None:
            name = f"{Path(self.md.name).stem or 'model'}_model"
        start = str(Path(self._get_setting("png_dir", str(Path.home()))) / f"{name}.png")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save view as PNG", start, "PNG image (*.png)")
        if not path:
            return None
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            Path(path).write_bytes(self.grab_png())
        except Exception as exc:                      # never raise out of a click; tell the user, log it
            log.warning("Save view as PNG failed: %s", exc, exc_info=True)
            self.notice(f"Could not save {Path(path).name}: {exc.__class__.__name__}: {exc}", "fail")
            return None
        self._save_setting("png_dir", str(Path(path).parent))
        self.viewSaved.emit(str(path))
        return path

    def notice(self, text: str, sev: str = "info", ms: int = 8000):
        """A short message card at the top of the viewport (the workspace's own error path); it fades after `ms`."""
        self.busy.theme = self.theme
        self._notice.set_text(text, sev)
        self._notice.setGeometry(self.stage.rect())
        self._notice.top = self.busy.top
        self._notice.relayout()
        self._notice.raise_()
        QtCore.QTimer.singleShot(int(ms), lambda: self._notice.set_text(None))

    # ================================================================ keys
    def _shortcuts(self):
        ctx = Qt.ShortcutContext.WidgetWithChildrenShortcut
        self._sc = {}

        def add(seq, fn, name):
            s = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            s.setContext(ctx)
            s.activated.connect(fn)
            self._sc[name] = s

        add(Qt.Key.Key_Left, lambda: self.step(-1), "prev")
        add(Qt.Key.Key_Right, lambda: self.step(1), "next")
        add(Qt.Key.Key_PageUp, lambda: self.step(10), "up10")
        add(Qt.Key.Key_PageDown, lambda: self.step(-10), "down10")
        add(Qt.Key.Key_Home, self.first_layer, "home")
        add(Qt.Key.Key_End, self.last_layer, "end")
        add(Qt.Key.Key_F, self.next_failure, "next_fail")             # F = next (the usual convention, brief v2 §8)
        add(QtGui.QKeySequence(Qt.Modifier.SHIFT | Qt.Key.Key_F), self.prev_failure, "prev_fail")
        add(Qt.Key.Key_Space, self._space, "play")
        add(Qt.Key.Key_P, self.toggle_watch, "print")
        add(Qt.Key.Key_Escape, self.stop_watch, "esc")              # v1.1 A4: Esc stops (only while watching)
        self._sc["esc"].setEnabled(False)
        for i, m in enumerate(C.MODES, 1):
            add(getattr(Qt.Key, f"Key_{i}"), lambda mm=m: self.set_mode(mm), f"mode{i}")
        for i, m in enumerate(C.OPTIONAL_MODES, len(C.MODES) + 1):     # v1.3: on while the mode is on
            add(getattr(Qt.Key, f"Key_{i}"), lambda mm=m: self.set_mode(mm), f"mode{i}")
            self._sc[f"mode{i}"].setEnabled(False)
        add(QtGui.QKeySequence(Qt.Modifier.CTRL | Qt.Key.Key_0), self.fit_view, "fit")

    # ================================================================ drag and drop
    def dragEnterEvent(self, ev):
        paths = mesh_paths(ev.mimeData())
        if paths:
            ev.acceptProposedAction()
            self.drop.theme = self.theme
            self.drop.show_for(f"Drop to open {Path(paths[0]).name}")
            if self.empty.isVisible():
                self.empty.set_hover(True)
        else:
            ev.ignore()

    def dragMoveEvent(self, ev):
        if mesh_paths(ev.mimeData()):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dragLeaveEvent(self, ev):
        self.drop.setVisible(False)
        self.empty.set_hover(False)

    def dropEvent(self, ev):
        self.drop.setVisible(False)
        self.empty.set_hover(False)
        paths = mesh_paths(ev.mimeData())
        if paths:
            ev.acceptProposedAction()
            self.fileDropped.emit(paths[0])

    # ================================================================ settings
    def _get_setting(self, key: str, default: Any) -> Any:
        if not self.persist:
            return default
        try:
            s = _settings()
            v = s.value(f"{SETTINGS_GROUP}/{key}", default)
            return v
        except Exception:
            return default

    def _save_setting(self, key: str, value: Any):
        if not self.persist or getattr(self, "_loading", False):
            return
        try:
            _settings().setValue(f"{SETTINGS_GROUP}/{key}", value)
        except Exception:
            pass

    @staticmethod
    def _bool(v: Any, default: bool) -> bool:
        if isinstance(v, bool):
            return v
        if v is None:
            return default
        return str(v).lower() in ("1", "true", "yes", "on")

    def _load_settings(self):
        self._loading = True
        try:
            for name, b in self.opt_btns.items():
                on = self._bool(self._get_setting(f"opt_{name}", self.layer_view.opts[name]), self.layer_view.opts[name])
                if name == "ruler":
                    on = False                      # the ruler is a momentary tool
                b.setChecked(on)
                self.layer_view.set_option(name, on)
            g = self._bool(self._get_setting("ghost", True), True)
            self.ghost_btn.setChecked(g)
            self.set_solid(self._bool(self._get_setting("solid", True), True))
            try:
                z = int(self._get_setting("zscale", 1))
            except (TypeError, ValueError):
                z = 1
            self.set_zscale(z)
            leg = self._bool(self._get_setting("legend", True), True)
            self.legend_btn.setChecked(leg)
            self._set_legend(leg)
        finally:
            self._loading = False


__all__ = ["Workspace", "Toolbar", "EmptyState", "BusyOverlay", "workspace_qss", "mesh_paths", "MESH_SUFFIXES"]
