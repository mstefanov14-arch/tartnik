"""
ajslice.gui.sheets — in-window sheets (v0.8): an overlay with a scrim and one centred card (title, close,
a scrolling body, an optional footer).  One level only — a sheet never opens another sheet; Esc or the close button
closes it.  Used for Export, Save to library, Keyboard shortcuts and About.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget)

from . import style as S
from . import tokens as T
from .widgets import Button, IconButton, label, overline

SP = T.SPACE


class Sheet(QWidget):
    """An overlay covering `host` (the window's central widget) with a centred card.

    Subclasses fill `self.body` (a QVBoxLayout inside a scroll area) and optionally `self.foot`."""

    closed = Signal()

    def __init__(self, host: QWidget, title: str, *, width: int = 720, subtitle: str = "", tall: bool = False) -> None:
        super().__init__(host)
        self._tall = tall
        self.setObjectName("Sheet")
        self._host = host
        self._w = int(width)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.card = QFrame(self)
        self.card.setProperty("role", "sheet")
        cl = QVBoxLayout(self.card)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        head = QFrame(self.card)
        head.setProperty("role", "sheet-head")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(20, 14, 12, 12)
        hl.setSpacing(8)
        tcol = QVBoxLayout()
        tcol.setSpacing(2)
        self.title = label(title, "heading", parent=head)
        tcol.addWidget(self.title)
        self.subtitle = label(subtitle, "muted", wrap=True, parent=head)
        self.subtitle.setVisible(bool(subtitle))
        tcol.addWidget(self.subtitle)
        hl.addLayout(tcol, 1)
        self.close_btn = IconButton("x", "Close (Esc)", size=16, parent=head)
        self.close_btn.clicked.connect(self.close_sheet)
        hl.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignTop)
        cl.addWidget(head)
        self.scroll = QScrollArea(self.card)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self.body = QVBoxLayout(inner)
        self.body.setContentsMargins(20, 16, 20, 20)
        self.body.setSpacing(SP["md"])
        self.scroll.setWidget(inner)
        cl.addWidget(self.scroll, 1)
        self.foot_frame = QFrame(self.card)
        self.foot_frame.setProperty("role", "sheet-foot")
        self.foot = QHBoxLayout(self.foot_frame)
        self.foot.setContentsMargins(20, 10, 16, 12)
        self.foot.setSpacing(8)
        self.foot_frame.hide()
        cl.addWidget(self.foot_frame)
        host.installEventFilter(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

    # ------------------------------------------------------------------ show / close
    def open_sheet(self) -> None:
        self.setGeometry(self._host.rect())
        self._place()
        self.show()
        self.raise_()
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def close_sheet(self) -> None:
        if self.isVisible():
            self.hide()
            self.closed.emit()

    def use_footer(self) -> QHBoxLayout:
        self.foot_frame.show()
        return self.foot

    # ------------------------------------------------------------------ layout / paint
    def _place(self) -> None:
        r = self.rect()
        w = min(self._w, max(320, r.width() - 64))
        hint = self.card.sizeHint().height()
        if self._tall:
            inner = self.scroll.widget().sizeHint().height() + 140
            hint = max(hint, inner)
        h = min(max(hint, 200), int(r.height() * 0.88))
        self.card.setGeometry((r.width() - w) // 2, max(24, (r.height() - h) // 2), w, h)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._place()

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj is self._host and ev.type() == QEvent.Type.Resize and self.isVisible():
            self.setGeometry(self._host.rect())
        return False

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        r, g, b, a = T.rgba(S.pal()["scrim"])
        p.fillRect(self.rect(), QColor(r, g, b, a))
        p.end()

    def mousePressEvent(self, ev) -> None:
        if not self.card.geometry().contains(ev.position().toPoint()):
            self.close_sheet()
            return
        super().mousePressEvent(ev)

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.close_sheet()
            return
        super().keyPressEvent(ev)

    def retheme(self, theme: str) -> None:
        self.update()


# --------------------------------------------------------------------------- #
# an image, enlarged (the coupon's feature map)
# --------------------------------------------------------------------------- #
class ImageSheet(Sheet):
    """One picture: fitted to the window by default, or at 100 % (scrollable both ways); *Save…* in the footer."""

    def __init__(self, host: QWidget, title: str, *, save=None, subtitle: str = "") -> None:
        super().__init__(host, title, width=4000, subtitle=subtitle, tall=True)
        from .widgets import SegmentedControl
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.body.setContentsMargins(16, 12, 16, 12)
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.body.addWidget(self.view, 1, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self._pm = None
        foot = self.use_footer()
        self.zoom = SegmentedControl([("fit", "Fit", "maximize-2", "Fit the picture to the window"),
                                      ("full", "100 %", "scan", "The picture at its own size (scroll to move)")],
                                     current="fit")
        self.zoom.changed.connect(lambda _k: self._rescale())
        foot.addWidget(self.zoom)
        self.size_lbl = label("", "caption")
        foot.addWidget(self.size_lbl)
        foot.addStretch(1)
        if save is not None:
            b = Button("Save map…", "secondary", icon_name="download", tooltip="Save the picture as a PNG file")
            b.clicked.connect(save)
            foot.addWidget(b)
            self.save_btn = b
        c = Button("Close", "ghost")
        c.clicked.connect(self.close_sheet)
        foot.addWidget(c)

    def set_image(self, pm, name: str = "") -> None:
        self._pm = pm
        self.size_lbl.setText(f"{name + '_map.png · ' if name else ''}{pm.width():,} × {pm.height():,} px")
        self._rescale()

    def _rescale(self) -> None:
        pm = self._pm
        if pm is None or pm.isNull():
            self.view.clear()
            return
        if self.zoom.current() == "full":
            self.view.setPixmap(pm)
            self.view.setFixedSize(pm.size())
            return
        vp = self.scroll.viewport().size()
        w, h = max(80, vp.width() - 32), max(80, vp.height() - 24)
        fitted = pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.view.setFixedSize(fitted.size())
        self.view.setPixmap(fitted)

    def _place(self) -> None:
        r = self.rect()
        w = max(320, r.width() - 64)
        h = max(200, int(r.height() * 0.9))
        self.card.setGeometry((r.width() - w) // 2, max(16, (r.height() - h) // 2), w, h)
        if getattr(self, "_pm", None) is not None and self.zoom.current() == "fit":
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._rescale)

    def open_sheet(self) -> None:
        super().open_sheet()
        self._rescale()


# --------------------------------------------------------------------------- #
# keyboard shortcuts
# --------------------------------------------------------------------------- #
#: v1.1 F9: every key the window binds (`gui.window` / `gui.project` actions) — test_v11_f9 checks that
#: each bound shortcut is listed here
APP_KEYS = [
    ("Ctrl+O", "Open model…"), ("Ctrl+Enter", "Slice (STL) · Generate (Parametric)"),
    ("Esc", "Cancel slicing · close a sheet · clear a search"), ("Ctrl+E", "Export…"),
    ("Ctrl+Shift+O", "Optimize for AJ…"), ("Ctrl+Shift+M", "Multi-material…"),
    ("Ctrl+Shift+S", "Save to library…"), ("Ctrl+F", "Search the settings"),
    ("Ctrl+,", "Settings: every setting in one place"),
    ("Ctrl+K", "Command palette"),
    ("Ctrl+1 · Ctrl+2 · Ctrl+3", "Slice STL · Parametric · Library"),
    ("Ctrl+N", "New / Reset (cancels a running slice)"),
    ("Ctrl+[ · Ctrl+]", "Settings panel · inspector on / off"), ("Ctrl+Shift+D", "Engineering detail (every Why open)"),
    ("Ctrl+Shift+L", "Dark / light theme"), ("F1", "User guide at this panel's section"),
    ("Ctrl+/", "Keyboard shortcuts"), ("Ctrl+Q", "Quit"),
]
PROJECT_KEYS = [
    ("Ctrl+Z", "Undo"), ("Ctrl+Y · Ctrl+Shift+Z", "Redo"), ("Ctrl+S", "Save project"),
    ("Ctrl+Alt+S", "Save project as…"), ("Ctrl+Alt+O", "Open project…"),
]
WORKSPACE_KEYS = [
    ("← · →", "Previous / next layer"), ("PgUp · PgDn", "± 10 layers"), ("Home · End", "First / last layer"),
    ("F · Shift+F", "Next / previous failure"), ("Space", "Play / pause"), ("1 – 4", "Model · Build-up 3D · Layer 2D · Split"),
    ("Ctrl+0", "Fit the view"), ("P", "Watch it print (on / off)"), ("Esc", "Stop watching"),
]
FIELD_KEYS = [("↑ · ↓", "Step a value"), ("PgUp · PgDn", "Step × 10"), ("Wheel", "Step (while the field has focus)")]


class ShortcutsSheet(Sheet):
    def __init__(self, host: QWidget) -> None:
        super().__init__(host, "Keyboard shortcuts", width=640, tall=True,
                         subtitle="The workspace keys work while the workspace has focus (click it first).")
        for title, rows in (("Application", APP_KEYS), ("Project and undo", PROJECT_KEYS), ("Workspace", WORKSPACE_KEYS),
                            ("Number fields", FIELD_KEYS)):
            self.body.addWidget(overline(title))
            grid = QGridLayout()
            grid.setHorizontalSpacing(16)
            grid.setVerticalSpacing(6)
            for i, (keys, what) in enumerate(rows):
                kw = QWidget()
                kl = QHBoxLayout(kw)
                kl.setContentsMargins(0, 0, 0, 0)
                kl.setSpacing(4)
                for part in keys.split(" · "):
                    k = label(part, "kbd")
                    kl.addWidget(k)
                kl.addStretch(1)
                kw.setMinimumWidth(170)
                grid.addWidget(kw, i, 0)
                grid.addWidget(label(what), i, 1)
            grid.setColumnStretch(1, 1)
            self.body.addLayout(grid)
        self.body.addStretch(1)


# --------------------------------------------------------------------------- #
# about
# --------------------------------------------------------------------------- #
def _ver(mod: str) -> str:
    try:
        m = __import__(mod)
        return str(getattr(m, "__version__", "") or "")
    except Exception:
        return ""


class AboutSheet(Sheet):
    def __init__(self, host: QWidget) -> None:
        import ajslice
        from PySide6 import __version__ as pyside_ver
        from PySide6.QtCore import qVersion
        super().__init__(host, "About Tartnik", width=620,
                         subtitle="STL → fabrication rules → AutoLISP (.lsp) for aerosol-jet printing on an Optomec AJ300.")
        v = getattr(ajslice, "__version__", "") or "—"
        lines = [("Tartnik (ajslice)", v), ("Python", sys.version.split()[0]), ("Qt", qVersion()), ("PySide6", pyside_ver),
                 ("pyqtgraph", _ver("pyqtgraph") or "—"), ("PyOpenGL", _ver("OpenGL") or "—")]
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        for i, (k, val) in enumerate(lines):
            grid.addWidget(label(k, "muted"), i, 0)
            grid.addWidget(label(val, "value"), i, 1)
        grid.setColumnStretch(1, 1)
        self.body.addLayout(grid)
        self.body.addWidget(overline("Licences"))
        lic = [("Open Sans", "SIL Open Font License 1.1", "fonts/OFL_OpenSans.txt"),
               ("Source Code Pro", "SIL Open Font License 1.1", "fonts/OFL_SourceCodePro.txt"),
               ("Lucide icons", "ISC License", "icons/LICENSE_lucide.txt"),
               ("Qt / Qt for Python (PySide6)", "GNU LGPL v3", "—"),
               ("pyqtgraph", "MIT License", "—")]
        g2 = QGridLayout()
        g2.setHorizontalSpacing(16)
        g2.setVerticalSpacing(4)
        for i, (name, what, f) in enumerate(lic):
            n = label(name)
            w = label(what, "muted")
            tip = f"ajslice/gui/{f}" if f != "—" else ""
            n.setToolTip(tip)
            w.setToolTip(tip)
            g2.addWidget(n, i, 0)
            g2.addWidget(w, i, 1)
        g2.setColumnStretch(1, 1)
        self.body.addLayout(g2)
        self.body.addWidget(label("Licence texts ship with the package: ajslice/gui/fonts/OFL_OpenSans.txt, "
                                  "OFL_SourceCodePro.txt and ajslice/gui/icons/LICENSE_lucide.txt.", "caption", wrap=True))
        self.body.addWidget(label("Colours follow the CMU brand palette (Carnegie Red, the Tartan status colours); "
                                  "no CMU logo is used. Every number marked (est.) is the app's own estimate; "
                                  "[ASSUMED] and [VERIFY] mark values you should check.", "muted", wrap=True))
        self.body.addStretch(1)


def __getattr__(name: str):
    if name == "MultiMaterialSheet":
        from .multimat_sheet import MultiMaterialSheet
        return MultiMaterialSheet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
