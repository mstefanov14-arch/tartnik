"""
ajslice.gui.widgets — the design-system components of the desktop app (v0.8, module; desktop GUI design notes).

Every colour comes from `tokens` (through style.py's QSS roles, or `style.pal()` at paint time); every icon from
`icons` (Lucide).  Components re-tint their icons when the theme changes: the window calls `retheme(theme)` on every
child that has it.

  NumberField        mono numeric input with unit suffix, range / step, optional blank, inline validation; keeps the
                     exact value it was given until the user edits it (no rounding drift)
  ParamRow           label · field · provenance pill · changed dot · reset (one settings row)
  TagLabel           a provenance pill
  CollapsibleSection overline header with chevron and an optional summary, a body
  SegmentedControl   exclusive checkable segments
  MetricTile         label + mono value (auto-shrinks to fit) + tooltip
  StatusChip         icon + word (+ text) pill in a status colour
  StatusLine         icon + one wrapped rich-text line
  Banner             inline message with a status edge, text, actions, optional dismiss
  Toast / ToastHost  corner notifications (success / info auto-dismiss; errors stay)
  SearchField        search icon, clear button, Esc clears
  Card               a raised group with a title row
  IconButton, Button tool / push buttons that re-tint their icon
  KeyValueList       label · value rows
  Stepper            Model › Size › Slice › Review › Export
  RowsModel, DataTable  dict rows → a dense sortable table (severity as icon + word)
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Optional, Sequence

from PySide6.QtCore import (QAbstractTableModel, QEvent, QModelIndex, QObject, QRect, QSize,
                            QSortFilterProxyModel, Qt, QTimer, Signal)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QKeyEvent, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPushButton, QSizePolicy, QStyle, QStyledItemDelegate,
                               QStyleOptionViewItem, QTableView, QToolButton, QVBoxLayout, QWidget)

from . import icons as I
from . import style as S
from . import tokens as T

SP = T.SPACE


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def set_prop(w: QWidget, name: str, value) -> None:
    """Set a dynamic style property and re-polish when it changed."""
    if w.property(name) != value:
        w.setProperty(name, value)
        S.repolish(w)


def must_read(lbl: QLabel) -> QLabel:
    """v1.6 work-package (review G12): a caption the user must read to go on is 12 px (11 px stays for units and hints)."""
    lbl.setProperty("need", "true")
    S.repolish(lbl)
    return lbl


def label(text: str = "", role: Optional[str] = None, *, wrap: bool = False, rich: bool = False,
          selectable: bool = False, parent: Optional[QWidget] = None) -> QLabel:
    lb = QLabel(parent)
    if role:
        lb.setProperty("role", role)
    lb.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    lb.setText(text)
    lb.setWordWrap(wrap)
    if selectable:
        lb.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lb


class WrapLabel(QLabel):
    """A word-wrapped label that is always as tall as its text needs at the width it really gets (v1.1 fix round 2,
    F4 — QA2 defect 9): a layout can size a wrapped label for a wider width than it ends up with (under a parent's
    maximum width, as on the optimizer's setup page) and cut its second line off; this one raises its own minimum
    height to `heightForWidth(width())` whenever its width or its text changes."""

    def __init__(self, text: str = "", role: Optional[str] = None, *, rich: bool = False,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        if role:
            self.setProperty("role", role)
        self.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.setText(text)

    def setText(self, text: str) -> None:            # noqa: N802 (Qt name)
        super().setText(text)
        self._fit()

    def _fit(self) -> None:
        w = self.width()
        if w <= 0:
            return
        h = self.heightForWidth(w)
        if h > 0 and h != self.minimumHeight():
            self.setMinimumHeight(h)

    def resizeEvent(self, ev) -> None:                # noqa: N802 (Qt name)
        super().resizeEvent(ev)
        self._fit()


def overline(text: str, parent: Optional[QWidget] = None) -> QLabel:
    return label(text.upper(), "overline", parent=parent)


def hline(parent: Optional[QWidget] = None) -> QFrame:
    f = QFrame(parent)
    f.setProperty("role", "divider")
    f.setFixedHeight(1)
    return f


def vsep(parent: Optional[QWidget] = None, height: int = 20) -> QFrame:
    f = QFrame(parent)
    f.setProperty("role", "vsep")
    f.setFixedSize(1, height)
    return f


_ICON_CACHE: dict = {}


def cached_icon(name: str, role: str = "text_2", *, theme: Optional[str] = None, color: Optional[str] = None) -> QIcon:
    """`icons.icon(...)` memoised per (name, role, theme, colour) — the same QIcon is shared by every button."""
    key = (name, role, theme or S.current_theme(), color)
    ic = _ICON_CACHE.get(key)
    if ic is None:
        ic = _ICON_CACHE[key] = I.icon(name, role, theme=key[2], color=color)
    return ic


def status_pixmap(sev: str, size: int = 16, theme: Optional[str] = None) -> QPixmap:
    parts = T.status_parts(sev, theme or S.current_theme())
    dpr = 1.0
    return I.pixmap(parts["icon"], size, parts["fill"], device_pixel_ratio=dpr)


def clear_layout(lay) -> None:
    """Remove and delete every item of a layout (nested layouts too).  The widgets keep their parent until the event
    loop deletes them: a `setParent(None)` widget is Python-owned, and Python's cycle collector could then delete it
    in the middle of a Qt walk over every widget (QA #19)."""
    while lay.count():
        it = lay.takeAt(0)
        w = it.widget()
        if w is not None:
            w.hide()
            w.deleteLater()
        elif it.layout() is not None:
            clear_layout(it.layout())


# --------------------------------------------------------------------------- #
# buttons
# --------------------------------------------------------------------------- #
class IconButton(QToolButton):
    """A tool button with a Lucide icon that follows the theme."""

    def __init__(self, icon_name: str, tooltip: str = "", *, role: str = "tool", icon_role: str = "text_2",
                 text: Optional[str] = None, checkable: bool = False, size: int = T.SIZE["icon"],
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._icon_name, self._icon_role, self._icon_color = icon_name, icon_role, None
        self.setProperty("role", role)
        self.setToolTip(tooltip)
        self.setCheckable(checkable)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(size, size))
        self.setAutoRaise(True)
        if text:
            self.setText(text)
            self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.retheme(S.current_theme())

    def set_icon(self, name: str, icon_role: Optional[str] = None, color: Optional[str] = None) -> None:
        self._icon_name = name
        if icon_role:
            self._icon_role = icon_role
        self._icon_color = color
        self.retheme(S.current_theme())

    def retheme(self, theme: str) -> None:
        self.setIcon(cached_icon(self._icon_name, self._icon_role, theme=theme, color=self._icon_color))


class Button(QPushButton):
    """A push button in a style role ('primary' | 'secondary' | 'ghost' | 'danger' | 'link'), optional icon."""

    def __init__(self, text: str, role: str = "secondary", *, icon_name: Optional[str] = None, tooltip: str = "",
                 large: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._icon_name = icon_name
        self.setProperty("role", role)
        if large:
            self.setProperty("size", "lg")
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retheme(S.current_theme())

    def set_role(self, role: str) -> None:
        set_prop(self, "role", role)
        self.retheme(S.current_theme())

    def set_icon_name(self, name: Optional[str]) -> None:
        self._icon_name = name
        self.retheme(S.current_theme())

    def retheme(self, theme: str) -> None:
        if not self._icon_name:
            self.setIcon(QIcon())
            return
        p = T.palette(theme)
        role = self.property("role")
        if role == "primary":
            self.setIcon(cached_icon(self._icon_name, theme=theme, color=p["on_accent"]))
        elif role == "danger":
            self.setIcon(cached_icon(self._icon_name, theme=theme, color=p["fail_text"]))
        else:
            self.setIcon(cached_icon(self._icon_name, "text_2", theme=theme))
        self.setIconSize(QSize(T.SIZE["icon"], T.SIZE["icon"]))


# --------------------------------------------------------------------------- #
# NumberField
# --------------------------------------------------------------------------- #
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d*)?$")


class NumberField(QLineEdit):
    """A numeric input: mono value, unit suffix inside the field, a range and a step (↑ / ↓, PgUp / PgDn ×10, the
    wheel while focused), an optional blank value (`optional=True`: blank = None, shown with `placeholder`), inline
    validation (red outline + `validityChanged(False, reason)`; the last valid value stays the value).

    The value given to `setValue` is kept EXACTLY (its text is rounded to `decimals` for display only) until the user
    edits the text — a preset value is never altered by display rounding."""

    valueEdited = Signal(object)          # the user typed / stepped to a valid value (None = blank)
    validityChanged = Signal(bool, str)

    def __init__(self, *, minimum: float, maximum: float, step: float = 1.0, decimals: int = 3,
                 integer: bool = False, optional: bool = False, placeholder: str = "", unit: str = "",
                 value: Optional[float] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "number")
        self._min, self._max, self._step = float(minimum), float(maximum), float(step)
        self._dec, self._int, self._opt = int(decimals), bool(integer), bool(optional)
        self._value: Optional[float] = None
        self._valid, self._msg = True, ""
        self._unit = QLabel(unit, self)
        self._unit.setProperty("role", "caption")
        self._unit.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setPlaceholderText(placeholder)
        self.textEdited.connect(self._on_edit)
        self.editingFinished.connect(self._on_finish)
        self.setValue(value)
        self._layout_unit()

    # ---- formatting / parsing
    def format(self, v: Optional[float]) -> str:
        if v is None:
            return ""
        if self._int:
            return str(int(round(v)))
        s = f"{float(v):.{self._dec}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s

    def parse(self, text: str) -> tuple[bool, Optional[float], str]:
        t = text.strip().replace(" ", "").replace(" ", "")
        if not t:
            if self._opt:
                return True, None, ""
            return False, None, "Enter a value"
        if _THOUSANDS.match(t):
            t = t.replace(",", "")
        try:
            v = float(t)
        except ValueError:
            return False, None, "Not a number" + (" (use a point for decimals)" if "," in t else "")
        if not math.isfinite(v):
            return False, None, "Not a number"
        if self._int and abs(v - round(v)) > 1e-9:
            return False, None, "A whole number"
        if v < self._min - 1e-12 or v > self._max + 1e-12:
            u = f" {self._unit.text()}" if self._unit.text() else ""
            return False, None, f"Between {self.format(self._min)} and {self.format(self._max)}{u}"
        return True, (float(int(round(v))) if self._int else v), ""

    # ---- API
    def value(self) -> Optional[float]:
        if self._value is None:
            return None
        return int(round(self._value)) if self._int else float(self._value)

    def setValue(self, v: Optional[float]) -> None:
        self._value = None if v is None else float(v)
        self.setText(self.format(self._value))
        self._set_valid(True, "")

    def isValid(self) -> bool:
        return self._valid

    def message(self) -> str:
        return self._msg

    def set_unit(self, unit: str) -> None:
        self._unit.setText(unit)
        self._layout_unit()

    def set_range(self, minimum: float, maximum: float) -> None:
        self._min, self._max = float(minimum), float(maximum)

    # ---- events
    def _on_edit(self, text: str) -> None:
        ok, v, msg = self.parse(text)
        if ok:
            self._value = v
            self._set_valid(True, "")
            self.valueEdited.emit(self.value())
        else:
            self._set_valid(False, msg)

    def _on_finish(self) -> None:
        if self._valid:
            cur = self.format(self._value)
            if self.text() != cur:
                self.setText(cur)

    def _step_by(self, n: float) -> None:
        if self.isReadOnly() or not self.isEnabled():
            return
        base = self._value if self._value is not None else (self._min if n > 0 else self._max)
        v = min(self._max, max(self._min, round(base + n * self._step, 9)))
        if self._int:
            v = float(int(round(v)))
        self._value = v
        self.setText(self.format(v))
        self._set_valid(True, "")
        self.valueEdited.emit(self.value())

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        k = ev.key()
        if k == Qt.Key.Key_Up:
            self._step_by(1)
        elif k == Qt.Key.Key_Down:
            self._step_by(-1)
        elif k == Qt.Key.Key_PageUp:
            self._step_by(10)
        elif k == Qt.Key.Key_PageDown:
            self._step_by(-10)
        else:
            super().keyPressEvent(ev)

    def wheelEvent(self, ev) -> None:
        if not self.hasFocus():
            ev.ignore()                       # the panel scrolls; a value changes only while the field has focus
            return
        d = ev.angleDelta().y()
        if d:
            self._step_by(1 if d > 0 else -1)
        ev.accept()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._layout_unit()

    def _layout_unit(self) -> None:
        txt = self._unit.text()
        fm = QFontMetrics(self._unit.font())
        w = fm.horizontalAdvance(txt) if txt else 0
        self._unit.setGeometry(self.width() - w - 8, 0, w + 2, self.height())
        self._unit.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.setTextMargins(0, 0, (w + 10) if txt else 0, 0)

    def _set_valid(self, ok: bool, msg: str) -> None:
        changed = ok != self._valid or msg != self._msg
        self._valid, self._msg = ok, msg
        set_prop(self, "invalid", "false" if ok else "true")
        if changed:
            self.validityChanged.emit(ok, msg)


# --------------------------------------------------------------------------- #
# tags, chips, status lines
# --------------------------------------------------------------------------- #
#: v1.6 work-package (review §5; process rule, Q3): ASSUMED / VERIFY / MISSING are user/process markers — for anyone else in the
#: lab each badge says in plain words what the mark means, what is assumed, and what would check it
BADGE_MEANING = {
    "ASSUMED": "Assumed: a best estimate, not yet measured on a print.",
    "VERIFY": "Check this: it comes from notes or the program's own reading, not from a print record.",
    "MISSING": "Missing: no value is known yet, so an estimate stands in for it.",
}
#: what would check a value, by the words in what the badge is about (first match); the last entry is the default
BADGE_CHECKS = (
    (("layer height",), "Print the calibration coupon, measure its height after a known number of layers, and fit "
                        "the preset (⋯ › Calibrate from images)."),
    (("critical angle", "angle"), "Print the calibration coupon's leaning pillars: the shallowest one that still "
                                  "stands gives the angle (⋯ › Calibrate from images)."),
    (("droplet", "drop "), "Measure single drops on the calibration coupon (⋯ › Calibrate from images)."),
    (("line width", "line", "bead", "trace"), "Measure printed lines on the calibration coupon (⋯ › Calibrate from "
                                               "images)."),
    (("clearance", "gap", "fuse"), "Measure the gaps that stay open on the calibration coupon (⋯ › Calibrate from "
                                   "images)."),
    (("arc", "stroke", "pillar", "pin"), "Measure the printed pillars on the calibration or joint coupon (⋯ › "
                                         "Calibrate from images)."),
    (("pass", "vmtools", "autocad", "feature"), "Run the file once through AutoCAD and VMTools and compare what they "
                                                "report."),
    ((), "A print of the calibration coupon, measured (⋯ › Calibrate from images), checks it."),
)
_BADGE_MARK = re.compile(r"\s*\[(?:ASSUMED|VERIFY|MISSING)\b[^\]]*\]")


def badge_tip(mark: str, what: str = "") -> str:
    """v1.6 work-package: the plain tooltip of an ASSUMED / VERIFY / MISSING badge — what the mark means, what it is about
    (`what`, the caller's own sentence, without its bracketed markers), and what would check it.  "" for any other
    badge word."""
    m = str(mark or "").strip().upper()
    if m not in BADGE_MEANING:
        return ""
    about = " ".join(_BADGE_MARK.sub("", str(what or "")).replace("— hover the line for the whole text", "").split())
    about = about.strip(" —;:")
    low = about.lower()
    check = next(c for words, c in BADGE_CHECKS if not words or any(w in low for w in words))
    parts = [BADGE_MEANING[m]]
    if about:
        parts.append(f"What: {about[:1].upper() + about[1:]}" + ("" if about[-1:] in ".?!" else "."))
    parts.append(f"What would check it: {check[:1].lower() + check[1:]}")
    return "\n".join(parts)


class TagLabel(QLabel):
    """A provenance pill: `tag` = 'preset' | 'default' | 'assumed' | 'verify' | 'user' | 'measured'.  v1.6 work-package: an
    ASSUMED / VERIFY / MISSING pill always carries a plain tooltip (`badge_tip`) built around the caller's own."""

    def __init__(self, text: str = "", tag: str = "preset", tooltip: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setProperty("role", "tag")
        self.setProperty("tag", tag)
        self.setToolTip(badge_tip(text, tooltip) or tooltip)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(16)

    def set_tag(self, text: str, tag: str, tooltip: str = "") -> None:
        self.setText(text)
        set_prop(self, "tag", tag)
        self.setToolTip(badge_tip(text, tooltip) or tooltip)


class StatusChip(QFrame):
    """icon + WORD (+ text) in a status colour (tokens.status_parts): never colour alone."""

    def __init__(self, sev: str = "info", text: str = "", *, word: bool = True, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("role", "chip")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 8, 2)
        lay.setSpacing(5)
        self._icon = QLabel(self)
        self._word = QLabel(self)
        f = self._word.font()
        f.setWeight(QFont.Weight.Bold)
        f.setPixelSize(11)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
        self._word.setFont(f)
        self._text = QLabel(self)
        self._text.setProperty("role", "small")
        lay.addWidget(self._icon)
        lay.addWidget(self._word)
        lay.addWidget(self._text)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._show_word = word
        self._sev = sev
        self.set_status(sev, text)

    def set_status(self, sev: str, text: str = "") -> None:
        self._sev = sev
        set_prop(self, "status", sev)
        parts = T.status_parts(sev, S.current_theme())
        self._icon.setPixmap(I.pixmap(parts["icon"], 14, parts["fill"]))
        self._word.setText(parts["word"])
        self._word.setVisible(self._show_word)
        self._word.setStyleSheet(f"color: {parts['text']};")
        self._text.setText(text)
        self._text.setVisible(bool(text))
        self._text.setStyleSheet(f"color: {parts['text']};")

    def retheme(self, theme: str) -> None:
        self.set_status(self._sev, self._text.text())


class StatusLine(QWidget):
    """A status icon + one wrapped rich-text line (the verdict's checks, notes, failure ranges)."""

    linkActivated = Signal(str)

    def __init__(self, sev: str = "info", html: str = "", *, icon_size: int = 14, small: bool = False,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(8)
        self._icon = QLabel(self)
        self._icon.setFixedWidth(icon_size + 2)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self._icon.setContentsMargins(0, 2, 0, 0)
        self._text = label("", "small" if small else None, wrap=True, rich=True, parent=self)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                           | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self._text.linkActivated.connect(self.linkActivated)
        self._text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        lay.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self._text, 1)
        self._sev, self._isz = sev, icon_size
        self.set(sev, html)

    def set(self, sev: str, html: str) -> None:
        self._sev = sev
        self._icon.setPixmap(status_pixmap(sev, self._isz))
        self._text.setText(html)

    def text(self) -> str:
        return self._text.text()

    def retheme(self, theme: str) -> None:
        self._icon.setPixmap(status_pixmap(self._sev, self._isz, theme))


class Banner(QFrame):
    """An inline message with a status edge, an icon, rich text, optional actions and a dismiss button."""

    dismissed = Signal()

    def __init__(self, sev: str = "info", html: str = "", *, dismissible: bool = False, title: str = "",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "banner")
        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 8, 8, 8)
        outer.setSpacing(8)
        self._icon = QLabel(self)
        self._icon.setFixedSize(18, 18)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        outer.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(6)
        self._title = label(title, "title", wrap=True, parent=self)
        self._title.setVisible(bool(title))
        self._text = label("", None, wrap=True, rich=True, parent=self)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._actions = QHBoxLayout()
        self._actions.setSpacing(6)
        col.addWidget(self._title)
        col.addWidget(self._text)
        col.addLayout(self._actions)
        outer.addLayout(col, 1)
        self._close = IconButton("x", "Dismiss", size=14, parent=self)
        self._close.clicked.connect(self._dismiss)
        self._close.setVisible(dismissible)
        outer.addWidget(self._close, 0, Qt.AlignmentFlag.AlignTop)
        self._sev = sev
        self.set(sev, html)

    def set(self, sev: str, html: str, title: Optional[str] = None) -> None:
        self._sev = sev
        set_prop(self, "status", sev)
        self._icon.setPixmap(status_pixmap(sev, 16))
        self._text.setText(html)
        self._text.setVisible(bool(html))
        if title is not None:
            self._title.setText(title)
            self._title.setVisible(bool(title))

    def add_action(self, btn: QAbstractItemView | QWidget) -> QWidget:
        self._actions.addWidget(btn)
        return btn

    def clear_actions(self) -> None:
        clear_layout(self._actions)

    def finish_actions(self) -> None:
        self._actions.addStretch(1)

    def _dismiss(self) -> None:
        self.hide()
        self.dismissed.emit()

    def retheme(self, theme: str) -> None:
        self._icon.setPixmap(status_pixmap(self._sev, 16, theme))


# --------------------------------------------------------------------------- #
# sections, segments, tiles, cards
# --------------------------------------------------------------------------- #
class CollapsibleSection(QWidget):
    """An overline header with a chevron (click to fold) and an optional summary on its right; `body` holds the
    content (a QVBoxLayout)."""

    toggled = Signal(bool)

    def __init__(self, title: str, *, expanded: bool = True, summary: str = "", parent: Optional[QWidget] = None,
                 key: str = "") -> None:
        super().__init__(parent)
        self.key = key or title
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(4)
        self._btn = IconButton("chevron-down", f"Show / hide {title}", role="disclosure", icon_role="text_muted",
                               text=title.upper().replace("&", "&&"), size=12, parent=self)
        self._btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn.clicked.connect(lambda: self.set_expanded(not self._expanded))
        self._summary = label(summary, "caption", parent=self)
        head.addWidget(self._btn)
        head.addStretch(1)
        head.addWidget(self._summary)
        self._head = QWidget(self)
        self._head.setLayout(head)
        lay.addWidget(self._head)
        self.content = QWidget(self)
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 4, 0, 8)
        self.body.setSpacing(SP["sm"])
        lay.addWidget(self.content)
        self._expanded = True
        self.set_expanded(expanded, emit=False)

    def set_expanded(self, on: bool, emit: bool = True) -> None:
        self._expanded = bool(on)
        self.content.setVisible(self._expanded)
        self._btn.set_icon("chevron-down" if self._expanded else "chevron-right")
        if emit:
            self.toggled.emit(self._expanded)

    def expanded(self) -> bool:
        return self._expanded

    def set_summary(self, text: str) -> None:
        self._summary.setText(text)

    def set_title(self, title: str) -> None:
        self._btn.setText(title.upper().replace("&", "&&"))

    def header_button(self) -> QToolButton:
        return self._btn


class SegmentedControl(QFrame):
    """Exclusive checkable segments in one frame; `changed(key)` when the user picks one (arrow keys too)."""

    changed = Signal(str)

    def __init__(self, items: Sequence[tuple], *, current: Optional[str] = None, stretch: bool = False,
                 shrink: bool = False, proportional: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "segmented")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QToolButton] = {}
        self._keys: list[str] = []
        for it in items:
            key, text = it[0], it[1]
            icon_name = it[2] if len(it) > 2 else None
            tip = it[3] if len(it) > 3 else ""
            b = IconButton(icon_name or "circle-dot", tip, role="segment", text=text, checkable=True, size=14,
                           parent=self) if icon_name else QToolButton(self)
            if not icon_name:
                b.setProperty("role", "segment")
                b.setText(text)
                b.setCheckable(True)
                b.setToolTip(tip)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
            if stretch:
                b.setSizePolicy(QSizePolicy.Policy.Ignored if shrink else QSizePolicy.Policy.Expanding,
                                QSizePolicy.Policy.Fixed)
                if shrink:
                    b.setMinimumWidth(24)
            b.clicked.connect(lambda _=False, k=key: self._pick(k))
            self._group.addButton(b)
            self._buttons[key] = b
            self._keys.append(key)
            lay.addWidget(b)
        if proportional:                     # v1.1 (G2): each segment as wide as its label needs (six kinds in 300 px)
            fm = QFontMetrics(self.font())
            for i, k in enumerate(self._keys):
                lay.setStretch(i, max(1, fm.horizontalAdvance(self._buttons[k].text()) + 8))
        self._current = current or (self._keys[0] if self._keys else "")
        if self._current in self._buttons:
            self._buttons[self._current].setChecked(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _pick(self, key: str) -> None:
        if key != self._current:
            self._current = key
            self.changed.emit(key)

    def current(self) -> str:
        return self._current

    def set_current(self, key: str, emit: bool = False) -> None:
        if key in self._buttons:
            self._buttons[key].setChecked(True)
            if key != self._current:
                self._current = key
                if emit:
                    self.changed.emit(key)

    def button(self, key: str) -> QToolButton:
        return self._buttons[key]

    def keys(self) -> list[str]:
        return list(self._keys)

    def set_compact(self, compact: bool) -> None:
        for b in self._buttons.values():
            if isinstance(b, IconButton):
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if compact
                                     else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        if ev.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self._keys:
            i = self._keys.index(self._current) if self._current in self._keys else 0
            i = (i + (1 if ev.key() == Qt.Key.Key_Right else -1)) % len(self._keys)
            self.set_current(self._keys[i], emit=True)
            return
        super().keyPressEvent(ev)

    def retheme(self, theme: str) -> None:
        for b in self._buttons.values():
            if isinstance(b, IconButton):
                b.retheme(theme)


class FitLabel(QLabel):
    """A one-line label whose font shrinks (down to `min_px`) to fit its width — tile values."""

    def __init__(self, text: str = "", px: int = 22, min_px: int = 13, parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self._px, self._min = px, min_px
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(px + 8)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._fit()

    def setText(self, text: str) -> None:
        super().setText(text)
        self._fit()

    def _fit(self) -> None:
        f = T.qfont("display")
        f.setFamily(T.FONT_MONO)
        px = self._px
        avail = max(10, self.width() - 2)
        while px > self._min:
            f.setPixelSize(px)
            if QFontMetrics(f).horizontalAdvance(self.text()) <= avail:
                break
            px -= 1
        f.setPixelSize(px)
        self.setFont(f)


class MetricTile(QFrame):
    """A metric tile: overline label + mono value (shrinks to fit) + optional caption; tooltip = the basis."""

    def __init__(self, label_text: str = "", value: str = "—", tooltip: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("role", "tile")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)
        self._label = overline(label_text, self)
        self._value = FitLabel(value, 22, 13, self)
        self._value.setStyleSheet("")
        self._value.setProperty("role", "numeric-l")
        lay.addWidget(self._label)
        lay.addWidget(self._value)
        self.setToolTip(tooltip)
        self.setMinimumHeight(T.SIZE["tile_h"])

    def set(self, label_text: str, value: str, tooltip: str = "", status: Optional[str] = None) -> None:
        self._label.setText(label_text.upper())
        self._value.setText(value)
        self.setToolTip(tooltip)
        set_prop(self, "status", status or "")

    def value_text(self) -> str:
        return self._value.text()


class Card(QFrame):
    """A raised group: an optional title row (title · right-side widgets) and a body layout."""

    def __init__(self, title: str = "", *, parent: Optional[QWidget] = None, padding: int = 12) -> None:
        super().__init__(parent)
        self.setProperty("role", "card")
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(padding, padding - 2, padding, padding)
        self._lay.setSpacing(SP["sm"])
        self.head = QHBoxLayout()
        self.head.setContentsMargins(0, 0, 0, 0)
        self.head.setSpacing(6)
        self.title = label(title, "title", parent=self)
        self.head.addWidget(self.title)
        self.head.addStretch(1)
        self._head_w = QWidget(self)
        self._head_w.setLayout(self.head)
        self._head_w.setVisible(bool(title))
        self._lay.addWidget(self._head_w)
        self.body = QVBoxLayout()
        self.body.setSpacing(SP["sm"])
        self._lay.addLayout(self.body)

    def set_title(self, text: str) -> None:
        self.title.setText(text)
        self._head_w.setVisible(bool(text) or self.head.count() > 2)

    def add_head_widget(self, w: QWidget) -> QWidget:
        self.head.addWidget(w)
        self._head_w.setVisible(True)
        return w


class KeyValueList(QWidget):
    """label (muted) · value (mono) rows."""

    def __init__(self, parent: Optional[QWidget] = None, *, label_w: int = 0) -> None:
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(4)
        self._grid.setColumnStretch(1, 1)
        self._label_w = label_w
        self._n = 0

    def clear(self) -> None:
        clear_layout(self._grid)
        self._n = 0

    def add(self, key: str, value: str, *, tooltip: str = "", mono: bool = True, rich: bool = False,
            sev: Optional[str] = None) -> QLabel:
        k = label(key, "muted", parent=self)
        k.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        if self._label_w:
            k.setMinimumWidth(self._label_w)
        v = label(value, "value" if mono else None, wrap=True, rich=rich, selectable=True, parent=self)
        if sev:
            v.setProperty("status", sev)
        v.setToolTip(tooltip)
        k.setToolTip(tooltip)
        self._grid.addWidget(k, self._n, 0)
        self._grid.addWidget(v, self._n, 1)
        self._n += 1
        return v


class Stepper(QWidget):
    """The STL workflow steps: done ✓ · current (accent) · not yet (muted)."""

    STEPS = ("Model", "Size", "Slice", "Review", "Export")

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._labels: dict[str, QLabel] = {}
        for i, name in enumerate(self.STEPS):
            if i:
                sep = label("›", "muted", parent=self)
                lay.addWidget(sep)
            lb = label(name, "small", parent=self)
            self._labels[name] = lb
            lay.addWidget(lb)
        lay.addStretch(1)
        self._states: dict[str, str] = {}
        self.set_states({"Model": "cur"})

    def set_states(self, states: dict[str, str]) -> None:
        self._states = dict(states)
        p = S.pal()
        for i, name in enumerate(self.STEPS):
            st = states.get(name, "todo")
            lb = self._labels[name]
            if st == "done":
                lb.setText(f"✓ {name}")
                lb.setStyleSheet(f"color: {p['text_2']};")
            elif st == "cur":
                lb.setText(f"{i + 1}  {name}")
                lb.setStyleSheet(f"color: {p['text']}; font-weight: 600; border-bottom: 2px solid {p['accent']};"
                                 " padding-bottom: 1px;")
            elif st == "ready":
                lb.setText(f"{i + 1}  {name}")
                lb.setStyleSheet(f"color: {p['text_2']};")
            else:
                lb.setText(f"{i + 1}  {name}")
                lb.setStyleSheet(f"color: {p['text_disabled']};")

    def states(self) -> dict[str, str]:
        return dict(self._states)

    def retheme(self, theme: str) -> None:
        self.set_states(self._states)


class SearchField(QLineEdit):
    """A search box: a leading search icon, a clear button, Esc clears."""

    def __init__(self, placeholder: str = "Search", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "search")
        self.setPlaceholderText(placeholder)
        self.setClearButtonEnabled(True)
        self._act = self.addAction(I.icon("search", "text_muted", theme=S.current_theme()),
                                   QLineEdit.ActionPosition.LeadingPosition)

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        if ev.key() == Qt.Key.Key_Escape and self.text():
            self.clear()
            return
        super().keyPressEvent(ev)

    def retheme(self, theme: str) -> None:
        self._act.setIcon(I.icon("search", "text_muted", theme=theme))


class ElideLabel(QLabel):
    """A one-line label that elides with … when narrower than its text (the full text in the tooltip)."""

    def __init__(self, text: str = "", role: Optional[str] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        if role:
            self.setProperty("role", role)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def minimumSizeHint(self) -> QSize:
        return QSize(24, super().minimumSizeHint().height())

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        fm = self.fontMetrics()
        txt = fm.elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        p.setPen(self.palette().color(self.foregroundRole()))
        p.setFont(self.font())
        p.drawText(self.rect(), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), txt)
        p.end()


class CurrentStack(QWidget):
    """A stacked container that takes the size of its CURRENT page (QStackedWidget takes its largest page's)."""

    currentChanged = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._pages: list[QWidget] = []
        self._cur = -1

    def addWidget(self, w: QWidget) -> int:
        self._pages.append(w)
        self._lay.addWidget(w)
        w.setVisible(len(self._pages) == 1)
        if self._cur < 0:
            self._cur = 0
        return len(self._pages) - 1

    def setCurrentWidget(self, w: QWidget) -> None:
        self.setCurrentIndex(self._pages.index(w))

    def setCurrentIndex(self, i: int) -> None:
        for j, w in enumerate(self._pages):
            w.setVisible(j == i)
        changed = i != self._cur
        self._cur = i
        if changed:
            self.currentChanged.emit(i)

    def currentWidget(self) -> Optional[QWidget]:
        return self._pages[self._cur] if 0 <= self._cur < len(self._pages) else None

    def currentIndex(self) -> int:
        return self._cur

    def count(self) -> int:
        return len(self._pages)

    def widget(self, i: int) -> QWidget:
        return self._pages[i]


# --------------------------------------------------------------------------- #
# ParamRow
# --------------------------------------------------------------------------- #
class ParamRow(QWidget):
    """One settings row: [reset / changed dot] label … field, the provenance pill ALWAYS under the label (one layout
    for every row at every panel width — QA #24); a third line shows an inline validation message (fail colour) when
    the field is invalid.  `search_text` is what the settings search matches."""

    resetRequested = Signal()

    def __init__(self, key: str, text: str, field: QWidget, *, help_text: str = "", field_w: int = 104,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.key = key
        self.field = field
        self._text = text
        self.search_text = f"{text} {key} {help_text}".casefold()
        self._grid = grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        lead = QWidget(self)
        lead.setFixedWidth(16)
        ll = QHBoxLayout(lead)
        ll.setContentsMargins(0, 0, 0, 0)
        self._dot = QLabel(lead)
        self._dot.setFixedSize(6, 6)
        self._dot.setToolTip("Changed from the preset")
        self.reset = IconButton("refresh-cw", "Reset to the preset value", size=12, parent=lead)
        self.reset.setFixedSize(16, 16)
        self.reset.clicked.connect(self.resetRequested)
        ll.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignCenter)
        ll.addWidget(self.reset, 0, Qt.AlignmentFlag.AlignCenter)
        self.label = ElideLabel(text, "label", parent=self)
        self.label.setToolTip(help_text)
        self._help = help_text
        self.tag = TagLabel("", "preset", parent=self)
        self.tag.hide()
        self._stacked = field_w <= 0
        if not self._stacked:
            field.setFixedWidth(field_w)
        field.setToolTip(help_text)
        self._field_w = field_w
        self._msg = label("", "caption", wrap=True, parent=self)
        self._msg.setProperty("status", "fail")
        self._msg.hide()
        grid.addWidget(lead, 0, 0, Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(self.label, 0, 1)
        if self._stacked:
            grid.addWidget(self.tag, 0, 2, Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(field, 1, 1, 1, 3)
            grid.setVerticalSpacing(4)
        else:
            grid.addWidget(self.tag, 1, 1, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            grid.addWidget(field, 0, 3, 2, 1, Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(self._msg, 2, 1, 1, 3)
        grid.setColumnStretch(1, 1)
        self.setMinimumHeight(T.SIZE["row_h"])
        self.set_changed(False)
        if isinstance(field, NumberField):
            field.validityChanged.connect(self._on_validity)

    def set_tags(self, tags: Sequence[tuple[str, str]], tooltip: str = "") -> None:
        if tags:
            text, style = tags[0]
            tip = tooltip + ("" if len(tags) == 1 else "\n\nTags: " + ", ".join(t for t, _ in tags))
            if badge_tip(text):                          # v1.6 work-package: the badge names its value ("Layer height: …")
                tip = f"{self._text}: {tooltip}"
            self.tag.set_tag(text, style, tip)
            self.tag.show()
        else:
            self.tag.hide()
        self.label.setToolTip(self._help + (f"\n\nSource: {tooltip}" if tooltip else ""))

    def set_changed(self, on: bool, can_reset: bool = True) -> None:
        p = S.pal()
        show_reset = bool(on and can_reset)
        self.reset.setVisible(show_reset)
        self.reset.setEnabled(show_reset)
        self._dot.setVisible(bool(on) and not show_reset)
        self._dot.setStyleSheet(f"background: {p['accent_text']}; border-radius: 3px;")

    def _on_validity(self, ok: bool, msg: str) -> None:
        self._msg.setText(msg)
        self._msg.setVisible(not ok)

    def set_message(self, text: Optional[str], sev: str = "fail") -> None:
        """v1.1 (G2): a message under the field from outside the field — a value the generator refuses although it is
        inside the field's own range (a lattice strut angle below the critical angle). None clears it."""
        self._msg.setProperty("status", sev)
        self._msg.style().unpolish(self._msg)
        self._msg.style().polish(self._msg)
        self._msg.setText(text or "")
        self._msg.setVisible(bool(text))

    def message(self) -> str:
        return self._msg.text() if self._msg.isVisibleTo(self) else ""

    def matches(self, q: str) -> bool:
        return not q or q.casefold() in self.search_text


# --------------------------------------------------------------------------- #
# toasts
# --------------------------------------------------------------------------- #
_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|~?/)[^\s'\"]+")


_NOBREAK = "\u2060"                      # WORD JOINER: an elided path stays on one line (no break after a "/")


def elide_paths(text: str, fm: QFontMetrics, width: int) -> str:
    """Long file paths in `text` elided in the MIDDLE to `width` px (the start and the file name stay readable); an
    elided path never wraps inside itself."""
    def one(m) -> str:
        t = m.group(0)
        if fm.horizontalAdvance(t) <= width:
            return t
        e = _elide_parts(t, fm, width) or fm.elidedText(t, Qt.TextElideMode.ElideMiddle, width)
        return e.replace("/", "/" + _NOBREAK).replace("\\", "\\" + _NOBREAK).replace("…", "…" + _NOBREAK)
    return _PATH_RE.sub(one, str(text))


def _elide_parts(path: str, fm: QFontMetrics, width: int) -> str:
    """v1.6 work-package (G16, a toast as wide as the inspector): a path elided by WHOLE folder names — its first folder, "…",
    the file name ("/tmp/…/run_final") — so no folder name is cut mid-word; when even that is too wide, the file name
    is cut at its end ("/tmp/…/run_fi…"); "" for a path of fewer than three parts."""
    sep = "\\" if ("\\" in path and "/" not in path) else "/"
    parts = path.split(sep)
    if len(parts) < 3:
        return ""
    last = parts[-1]
    keep = 2 if parts[0] == "" else 1           # "/tmp", "C:", "~": the root and its first folder stay
    best = ""
    for i in range(keep, len(parts) - 1):
        cand = sep.join(parts[:i]) + sep + "…" + sep + last
        if fm.horizontalAdvance(cand) > width:
            break
        best = cand
    if not best:                                  # the file name, cut at its end, after the first folder
        head = sep.join(parts[:keep]) + sep + "…" + sep
        if fm.horizontalAdvance(head) > width // 2:
            head = "…" + sep
        best = head + fm.elidedText(last, Qt.TextElideMode.ElideRight, max(10, width - fm.horizontalAdvance(head)))
    return best


class Toast(QFrame):
    """One notice: icon, text (long paths elided in the middle; the full text in the tooltip and `full_text`), an
    optional action, dismiss."""

    closed = Signal(object)
    WIDTH = 400
    TEXT_W = 318                                # WIDTH − margins (16) − spacing (16) − icon (18) − close (22) − border (2) = 326 (>= 318)

    def __init__(self, sev: str, text: str, *, action: Optional[tuple[str, Callable]] = None,
                 timeout_ms: Optional[int] = 4000, parent: Optional[QWidget] = None,
                 width: Optional[int] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "toast")
        self.sev = sev
        self.full_text = str(text)
        # v1.6 work-package (review G16): a toast fits the column it is shown over (the inspector, ≥ 300 px)
        self._w = int(min(self.WIDTH, max(280, width))) if width else self.WIDTH
        text_w = self.TEXT_W - (self.WIDTH - self._w)
        lay = QGridLayout(self)
        lay.setContentsMargins(10, 10, 6, 10)
        lay.setHorizontalSpacing(8)
        lay.setVerticalSpacing(4)
        lay.setColumnStretch(1, 1)
        ic = QLabel(self)
        ic.setFixedSize(18, 18)
        ic.setPixmap(status_pixmap(sev, 16))
        lay.addWidget(ic, 0, 0, Qt.AlignmentFlag.AlignTop)
        self.text = label("", None, wrap=True, rich=False, selectable=True, parent=self)
        self.text.setFixedWidth(text_w)
        self.text.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)     # first line = the icon
        self.text.ensurePolished()              # the stylesheet's font, not the default one, measures the path
        shown = elide_paths(text, QFontMetrics(self.text.font()), text_w - 40)
        shown, rest = split_line(shown)                 # v1.3 (item 3): one line ≤ 100 characters
        self.text.setText(shown)
        if shown != str(text) or rest or len(str(text)) > 120:
            self.text.setToolTip(str(text))
            self.setToolTip(str(text))
        lay.addWidget(self.text, 0, 1)
        x = IconButton("x", "Dismiss", size=14, parent=self)
        x.setFixedSize(22, 22)
        x.clicked.connect(self.close_toast)
        lay.addWidget(x, 0, 2, Qt.AlignmentFlag.AlignTop)
        if action:                              # the action under the text: the text keeps the full width
            b = Button(action[0], "ghost", parent=self)
            b.clicked.connect(action[1])
            lay.addWidget(b, 1, 1, Qt.AlignmentFlag.AlignLeft)
            self.action_button = b
        else:
            self.action_button = None
        self.setFixedWidth(self._w)
        if timeout_ms:
            self._timer = QTimer(self)          # a child: it dies with the toast (never fires on a deleted one)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self.close_toast)
            self._timer.start(int(timeout_ms))

    def close_toast(self) -> None:
        if self.isVisible() or self.parent() is not None:
            self.hide()
            self.closed.emit(self)


class ToastHost(QWidget):
    """Stacks toasts in the bottom-right corner of `region()` (a rect in `anchor` coordinates — the window gives the
    workspace's corner, so a toast never covers the action bar: QA #21) or of `anchor`.  Its geometry hugs the toasts,
    so it never blocks clicks elsewhere.  `watch` = widgets whose moves / resizes re-place the stack."""

    def __init__(self, anchor: QWidget, *, region: Optional[Callable[[], Any]] = None,
                 watch: Sequence[QWidget] = ()) -> None:
        super().__init__(anchor)
        self._anchor = anchor
        self._region = region
        self._toasts: list[Toast] = []
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(8)
        self._watch = [anchor, *watch]
        for w in self._watch:
            w.installEventFilter(self)
        self.hide()

    def show_toast(self, sev: str, text: str, *, action: Optional[tuple[str, Callable]] = None,
                   timeout_ms: Optional[int] = None) -> Toast:
        if timeout_ms is None:
            timeout_ms = None if sev == "fail" else 4500          # errors stay until dismissed
        t = Toast(sev, text, action=action, timeout_ms=timeout_ms, parent=self, width=self._fit_width())
        t.closed.connect(self._remove)
        self._toasts.append(t)
        if len(self._toasts) > 4:
            self._remove(self._toasts[0])
        self._lay.addWidget(t)
        t.show()                                # a child added to a visible host must be shown before it is measured
        self.show()
        self._place()
        self.raise_()
        return t

    def toasts(self) -> list[Toast]:
        return list(self._toasts)

    def _remove(self, t: Toast) -> None:
        if t in self._toasts:
            self._toasts.remove(t)
            self._lay.removeWidget(t)
            t.deleteLater()
        if not self._toasts:
            self.hide()
        else:
            self._place()

    def reposition(self) -> None:
        if self._toasts:
            self._place()

    def _area(self):
        a = None
        if self._region is not None:
            try:
                a = self._region()
            except Exception:
                a = None
        if a is None or a.width() < 200:
            a = self._anchor.rect().adjusted(0, 0, 0, -T.SIZE["statusbar_h"])
        return a

    def _fit_width(self) -> int:
        """v1.6 work-package (G16): the width a new toast takes — the region's, less its margins, at most `Toast.WIDTH`."""
        return int(min(Toast.WIDTH, max(200, self._area().width() - 16)))

    def _place(self) -> None:
        a = self._area()
        sz = self.sizeHint()
        w = max([t.width() for t in self._toasts] or [min(Toast.WIDTH, max(200, a.width() - 32))])
        h = self._lay.totalHeightForWidth(w) if self._lay.hasHeightForWidth() else sz.height()
        h = max(h, self._lay.totalMinimumSize().height())          # wrapped lines are never clipped
        self.setGeometry(max(0, a.right() - w - 8), a.bottom() - h - 12, w, h)
        self.raise_()

    def event(self, ev: QEvent) -> bool:
        r = super().event(ev)
        if ev.type() == QEvent.Type.LayoutRequest and self._toasts:
            self._place()                       # a toast changed its height (polish, a font): the stack follows
        return r

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj in self._watch and ev.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show,
                                                 QEvent.Type.Hide) and self._toasts:
            self._place()
        return False


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
class RowsModel(QAbstractTableModel):
    """dict rows → a table.  `columns` = [(key, header, kind)] with kind 'text' | 'num' | 'int' | 'sev' | 'mono';
    `fmt` = {key: callable(value) -> str} for custom cells; `row_sev` = a key whose truthy value tints the whole
    row as FAIL (the lean table's below_critical).  v1.3 (2026-11-07): a row may carry `_tip_<key>` (that cell's
    tooltip, in place of its own text) and `_badge_<key>` (a status — "warn" — that shows the cell as a badge word)."""

    def __init__(self, columns: Sequence[tuple[str, str, str]] = (), rows: Sequence[dict] = (), *,
                 decimals: Optional[dict] = None, row_fail_key: Optional[str] = None,
                 tooltips: Optional[dict] = None, sort_keys: Optional[dict] = None,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._cols = list(columns)
        self._rows = list(rows)
        self._dec = dict(decimals or {})
        self._row_fail = row_fail_key
        self._tips = dict(tooltips or {})
        self._sort_keys = dict(sort_keys or {})          # {key: row → a number}: what the column sorts by

    def set_rows(self, rows: Sequence[dict], columns: Optional[Sequence[tuple[str, str, str]]] = None) -> None:
        self.beginResetModel()
        self._rows = list(rows)
        if columns is not None:
            self._cols = list(columns)
        self.endResetModel()

    def rows(self) -> list[dict]:
        return list(self._rows)

    def row(self, i: int) -> dict:
        return self._rows[i]

    def columns(self) -> list[tuple[str, str, str]]:
        return list(self._cols)

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._cols)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole and 0 <= section < len(self._cols):
                return self._cols[section][1]
            if role == Qt.ItemDataRole.ToolTipRole and 0 <= section < len(self._cols):
                return self._tips.get(self._cols[section][0], self._cols[section][1])
        return None

    def _text(self, key: str, kind: str, v: Any) -> str:
        if v is None:
            return ""
        if kind == "sev":
            return str(v).upper()
        if kind in ("num", "int") and isinstance(v, (int, float)) and not isinstance(v, bool):
            if kind == "int" or isinstance(v, int):
                return f"{int(v):,}" if kind == "int" or abs(v) >= 1000 else str(v)
            nd = self._dec.get(key, 1)
            return f"{float(v):,.{nd}f}"
        if isinstance(v, bool):
            return "yes" if v else "no"
        return str(v)

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r = self._rows[index.row()]
        key, _, kind = self._cols[index.column()]
        v = r.get(key)
        if role == Qt.ItemDataRole.DisplayRole:
            return self._text(key, kind, v)
        if role == Qt.ItemDataRole.EditRole:            # sorting
            if key in self._sort_keys:
                return float(self._sort_keys[key](r))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
            return "" if v is None else str(v)
        if role == Qt.ItemDataRole.ToolTipRole:
            if f"_tip_{key}" in r:                      # v1.3 (2026-11-07): the cell's own tooltip (the full note)
                return r.get(f"_tip_{key}") or None
            t = self._text(key, kind, v)
            return t if len(t) > 24 else None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if kind in ("num", "int"):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.FontRole and r.get(f"_badge_{key}"):      # a marker shown as a badge word
            f = T.qfont("small")
            f.setWeight(QFont.Weight.DemiBold)
            return f
        if role == Qt.ItemDataRole.FontRole and kind in ("num", "int", "mono", "sev"):
            f = T.qfont("numeric_s")
            if kind == "sev":
                f = T.qfont("small")
                f.setWeight(QFont.Weight.DemiBold)
            return f
        p = S.pal()
        if role == Qt.ItemDataRole.ForegroundRole:
            if r.get(f"_badge_{key}"):
                return QColor(T.status_parts(str(r[f"_badge_{key}"]), S.current_theme())["text"])
            if kind == "sev" and v:
                return QColor(T.status_parts(str(v), S.current_theme())["text"])
            if self._row_fail and r.get(self._row_fail):
                return QColor(p["fail_text"])
            return None
        if role == Qt.ItemDataRole.DecorationRole and kind == "sev" and v:
            return status_pixmap(str(v).lower(), 12)
        return None


def two_lines(text: str, fm: QFontMetrics, width: int) -> list[str]:
    """`text` word-wrapped into at most two lines of `width` px, the second elided ("…") when it does not fit."""
    t = " ".join(str(text or "").split())
    if fm.horizontalAdvance(t) <= width:
        return [t]
    words, line1 = t.split(" "), ""
    for i, wd in enumerate(words):
        cand = f"{line1} {wd}".strip()
        if fm.horizontalAdvance(cand) <= width:
            line1 = cand
            continue
        if not line1:                               # one word wider than the cell
            return [fm.elidedText(t, Qt.TextElideMode.ElideRight, width)]
        return [line1, fm.elidedText(" ".join(words[i:]), Qt.TextElideMode.ElideRight, width)]
    return [line1]


class TwoLineDelegate(QStyledItemDelegate):
    """A text cell drawn on up to two lines (word wrap, the rest elided; the full text stays in the tooltip) — the flags
    table's message in a narrow inspector (round 2, QA #13).  `prefix_col`: a column whose text leads the cell
    ("CODE · message") while that column is hidden."""

    def __init__(self, parent: Optional[QObject] = None, prefix_col: Optional[int] = None,
                 prefix_only: bool = False) -> None:
        super().__init__(parent)
        self.prefix_col = prefix_col
        self.prefix_only = bool(prefix_only)     # v1.6 work-package (G3): the prefix alone (the cell's text: its tooltip)

    def paint(self, painter: QPainter, option, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        view = opt.widget
        if self.prefix_col is not None and isinstance(view, QTableView) and view.isColumnHidden(self.prefix_col):
            pre = index.siblingAtColumn(self.prefix_col).data()
            if pre:
                text = pre if self.prefix_only else f"{pre} · {text}"
        opt.text = ""
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        r = opt.rect.adjusted(6, 2, -6, -2)
        fm = QFontMetrics(opt.font)
        lines = two_lines(text, fm, r.width())
        fg = index.data(Qt.ItemDataRole.ForegroundRole)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        color = (opt.palette.highlightedText().color() if selected else
                 (fg.color() if hasattr(fg, "color") else fg) if fg is not None else opt.palette.text().color())
        painter.save()
        painter.setFont(opt.font)
        painter.setPen(QColor(color))
        lh = fm.lineSpacing()
        y = r.top() + max(0, (r.height() - lh * len(lines)) // 2)
        for ln in lines:
            painter.drawText(QRect(r.left(), y, r.width(), lh),
                             int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), ln)
            y += lh
        painter.restore()


class DataTable(QTableView):
    """A dense, sortable table over a RowsModel; `rowActivated(dict)` on click / Enter."""

    rowActivated = Signal(dict)

    def __init__(self, model: RowsModel, parent: Optional[QWidget] = None, *, stretch_col: Optional[int] = -1,
                 sortable: bool = True, initial_sort: Optional[tuple[int, Qt.SortOrder]] = None,
                 narrow: Optional[tuple[int, Sequence[int]]] = None, two_line_col: Optional[int] = None,
                 two_line_prefix_col: Optional[int] = None, prefix_only: bool = False,
                 narrow_header: bool = True) -> None:
        super().__init__(parent)
        self.setProperty("dense", "true")
        self._narrow_header = bool(narrow_header)       # v1.6 work-package (G3): False — no header row in the narrow list
        self._model = model
        self._proxy = QSortFilterProxyModel(self)
        self._proxy.setSourceModel(model)
        self._proxy.setSortRole(Qt.ItemDataRole.EditRole)
        self.setModel(self._proxy)
        self.setSortingEnabled(sortable)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(22)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setWordWrap(False)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._stretch = stretch_col
        self._narrow = narrow                   # (width, columns): below that width those columns hide
        self._two_line_col = two_line_col       # below the narrow width this column wraps onto two lines
        self._narrow_on: Optional[bool] = None
        self._two_line = (TwoLineDelegate(self, two_line_prefix_col, prefix_only) if two_line_col is not None
                          else None)
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        if sortable and initial_sort is not None:
            self.sortByColumn(int(initial_sort[0]), initial_sort[1])
        self.clicked.connect(self._activate)
        self.activated.connect(self._activate)
        model.modelReset.connect(self._fit)
        self._fit()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self._narrow:
            w, cols = self._narrow
            hide = self.width() < w
            for c in cols:
                if self.isColumnHidden(c) != hide:
                    self.setColumnHidden(c, hide)
            if self._two_line is not None and hide != self._narrow_on:
                self._narrow_on = hide
                self.setItemDelegateForColumn(self._two_line_col, self._two_line if hide else None)
                lh = QFontMetrics(self.font()).lineSpacing()
                self.verticalHeader().setDefaultSectionSize(2 * lh + 8 if hide else 22)
                if not self._narrow_header:
                    self.horizontalHeader().setVisible(not hide)

    def source(self) -> RowsModel:
        return self._model

    def _activate(self, idx: QModelIndex) -> None:
        if idx.isValid():
            src = self._proxy.mapToSource(idx)
            self.rowActivated.emit(self._model.row(src.row()))

    def _fit(self) -> None:
        """Columns sized to their contents (≤ 340 px); `stretch_col` = the column that takes the rest (-1 = the last)
        — with a column index it is the one that gives way when the table is narrow (the others stay readable)."""
        self.resizeColumnsToContents()
        n = self._model.columnCount()
        hh = self.horizontalHeader()
        for i in range(n):
            if self.columnWidth(i) > 340:
                self.setColumnWidth(i, 340)
        if self._stretch is None or not n:
            return
        if self._stretch == -1:
            hh.setStretchLastSection(True)
        elif 0 <= self._stretch < n:
            hh.setStretchLastSection(False)
            for i in range(n):
                hh.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch if i == self._stretch else
                                        QHeaderView.ResizeMode.ResizeToContents)

    def fit_height(self, max_rows: int = 12) -> None:
        """A table that grows with its rows up to `max_rows` (then scrolls)."""
        n = min(max_rows, max(1, self._model.rowCount()))
        h = self.horizontalHeader().height() or 24
        self.setFixedHeight(h + n * self.verticalHeader().defaultSectionSize() + 4)


# --------------------------------------------------------------------------- #
# v1.0 (module): progressive disclosure — the "Why" dropdown, paragraphs, the ⓘ popover, layer chips
# --------------------------------------------------------------------------- #
#: the global "Engineering detail" switch (⋯ menu, remembered by the window): every Why dropdown and detail group
#: opens while it is on; a dropdown made while it is on starts open
DETAIL = {"on": False}
#: v1.3 fix round (2026-11-07): a Why's rows that name the slicer's own terms — the layer index k, the check codes, the
#: feature ids — show only with Engineering detail on; the plain Why keeps the plain rows and its bullets
ENGINEERING_ROWS = ("Where", "Checks", "Features")


def _esc(text: Any) -> str:
    import html as _h
    return _h.escape(str(text), quote=False)


class ParaLabel(QLabel):
    """A label that holds ONE text and shows it as short paragraphs (`ui.plain.split_para`, ≤ 40 words each) — the
    v0.8 explanation text, formatted for reading instead of a wall of text.  `text()` returns the text as given (what
    it holds); `paragraphs()` what it shows."""

    def __init__(self, text: str = "", role: Optional[str] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        if role:
            self.setProperty("role", role)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._src = ""
        self._paras: list[str] = []
        self.setText(text)

    def setText(self, text: str) -> None:            # noqa: N802 (Qt name)
        from ..services.plain import split_para
        self._src = str(text or "")
        self._paras = split_para(self._src)
        html = "".join(f'<p style="margin:0 0 6px 0">{_esc(p)}</p>' for p in self._paras)
        super().setText(html)

    def text(self) -> str:                             # noqa: D401 - Qt name
        return self._src

    def paragraphs(self) -> list[str]:
        return list(self._paras)


class WhyDropdown(QFrame):
    """A "Why ▾" disclosure laid out for reading (process rule: "the full rationale in a dropdown … formatted for
    legibility instead of a wall of text"): a clickable header (chevron + `title`, a QLabel), and a body with a heading,
    key–value rows (muted key · mono value with its unit), short bullets, optional extra widgets (a table) and a muted
    "Basis" block last (formulas, [ASSUMED] / [VERIFY], sources).  Collapsed by default; the Engineering detail switch
    opens every one (`DETAIL`)."""

    toggled = Signal(bool)

    def __init__(self, title: str = "Why", *, expanded: Optional[bool] = None, parent: Optional[QWidget] = None,
                 rich_title: bool = True) -> None:
        super().__init__(parent)
        self.setProperty("role", "why")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.head = QFrame(self)
        self.head.setProperty("role", "why-head")
        self.head.setCursor(Qt.CursorShape.PointingHandCursor)
        self.head.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.head.installEventFilter(self)
        hl = QHBoxLayout(self.head)
        hl.setContentsMargins(2, 2, 6, 2)
        hl.setSpacing(4)
        self.chev = QLabel(self.head)
        self.chev.setFixedWidth(14)
        hl.addWidget(self.chev, 0, Qt.AlignmentFlag.AlignTop)
        self.title = label("", "why-title", wrap=True, rich=rich_title, parent=self.head)
        self.title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        hl.addWidget(self.title, 1)
        lay.addWidget(self.head)
        self.body_frame = QFrame(self)
        self.body_frame.setProperty("role", "why-body")
        self.body = QVBoxLayout(self.body_frame)
        self.body.setContentsMargins(12, 10, 12, 10)
        self.body.setSpacing(6)
        self.heading = label("", "why-heading", wrap=True, parent=self.body_frame)
        self.body.addWidget(self.heading)
        self.rows_w = QWidget(self.body_frame)
        self.rows = QGridLayout(self.rows_w)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setHorizontalSpacing(12)
        self.rows.setVerticalSpacing(3)
        self.rows.setColumnStretch(1, 1)
        self.body.addWidget(self.rows_w)
        self.bullets_w = QWidget(self.body_frame)
        self.bullets = QVBoxLayout(self.bullets_w)
        self.bullets.setContentsMargins(0, 2, 0, 0)
        self.bullets.setSpacing(3)
        self.body.addWidget(self.bullets_w)
        self.extra = QVBoxLayout()
        self.extra.setSpacing(6)
        self.body.addLayout(self.extra)
        self.basis_frame = QFrame(self.body_frame)
        self.basis_frame.setProperty("role", "basis")
        bl = QVBoxLayout(self.basis_frame)
        bl.setContentsMargins(8, 4, 4, 4)
        bl.setSpacing(2)
        self.basis_head = label("BASIS", "basis-head", parent=self.basis_frame)
        bl.addWidget(self.basis_head)
        self.basis = QVBoxLayout()                   # set_basis() lines
        self.basis.setSpacing(2)
        bl.addLayout(self.basis)
        self.basis_extra = QVBoxLayout()             # persistent basis widgets (captions a panel keeps)
        self.basis_extra.setSpacing(2)
        bl.addLayout(self.basis_extra)
        self.body.addWidget(self.basis_frame)
        lay.addWidget(self.body_frame)
        self._has_body = True
        self._expanded = False
        self.set_title(title)
        self.set_expanded(DETAIL["on"] if expanded is None else bool(expanded), emit=False)

    # ------------------------------------------------------------------ content
    def set_title(self, html: str) -> None:
        self.title.setText(html)

    def set_rationale(self, r: Any) -> None:
        """A `ui.plain.Rationale` → heading, rows, bullets, basis (each paragraph ≤ 40 words — plain.split_para).
        v1.3 (item 3): every line through `adapters.ui_marks` — "(est.)", never "(ours)", no attribution."""
        from ..services.plain import split_para
        from .adapters import ui_marks
        self.heading.setText(ui_marks(str(getattr(r, "heading", "") or "")))
        self.heading.setVisible(bool(self.heading.text()))
        clear_layout(self.rows)
        for i, (k, v) in enumerate(getattr(r, "rows", None) or []):
            kl = label(str(k), "kv-key", parent=self.rows_w)
            kl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            vl = label(ui_marks(str(v)), "kv-val", wrap=True, selectable=True, parent=self.rows_w)
            self.rows.addWidget(kl, i, 0)
            self.rows.addWidget(vl, i, 1)
            if str(k) in ENGINEERING_ROWS:
                for w in (kl, vl):
                    w.setProperty("engRow", True)
        self.show_engineering(DETAIL["on"])
        clear_layout(self.bullets)
        for b in getattr(r, "bullets", None) or []:
            for p in split_para(ui_marks(b)):
                self.bullets.addWidget(label("•  " + p, "bullet", wrap=True, selectable=True, parent=self.bullets_w))
        self.bullets_w.setVisible(bool(getattr(r, "bullets", None)))
        self.set_basis(getattr(r, "basis", None) or [])

    def show_engineering(self, on: bool) -> None:
        """v1.3 fix round (2026-11-07): the engineering rows (`ENGINEERING_ROWS`) show while Engineering detail is
        on."""
        shown = 0
        for i in range(self.rows.count()):
            w = self.rows.itemAt(i).widget()
            if w is None:
                continue
            eng = bool(w.property("engRow"))
            w.setVisible(bool(on) or not eng)
            shown += int(bool(on) or not eng)
        self.rows_w.setVisible(shown > 0)

    def set_basis(self, lines: Sequence[str]) -> None:
        from ..services.plain import split_para
        from .adapters import ui_marks
        clear_layout(self.basis)
        lines = [p for ln in lines for p in split_para(ui_marks(ln))]
        for ln in lines:
            self.basis.addWidget(label(ln, "basis", wrap=True, selectable=True, parent=self.basis_frame))
        self._basis_lines = bool(lines)
        self._update_basis()

    def add_basis(self, w: QWidget) -> QWidget:
        """A persistent widget in the Basis block (a caption the owner updates)."""
        self.basis_extra.addWidget(w)
        return w

    def _update_basis(self) -> None:
        extra = any(not self.basis_extra.itemAt(i).widget().isHidden() for i in range(self.basis_extra.count())
                    if self.basis_extra.itemAt(i).widget() is not None)
        self.basis_frame.setVisible(bool(getattr(self, "_basis_lines", False)) or extra)

    def add_extra(self, w: QWidget) -> QWidget:
        self.extra.addWidget(w)
        return w

    def set_has_body(self, on: bool) -> None:
        """No body (e.g. an OK layer): the header is a plain line without a chevron."""
        self._has_body = bool(on)
        self.head.setCursor(Qt.CursorShape.PointingHandCursor if on else Qt.CursorShape.ArrowCursor)
        self.head.setFocusPolicy(Qt.FocusPolicy.StrongFocus if on else Qt.FocusPolicy.NoFocus)
        self.set_expanded(self._expanded, emit=False)

    # ------------------------------------------------------------------ state
    def set_expanded(self, on: bool, emit: bool = True) -> None:
        self._expanded = bool(on)
        self.body_frame.setVisible(self._expanded and self._has_body)
        self.chev.setVisible(self._has_body)
        self.chev.setPixmap(I.pixmap("chevron-down" if self._expanded else "chevron-right", 12,
                                     S.pal()["accent_text"]))
        self.head.setToolTip(("Hide the details" if self._expanded else "Show the full rationale")
                             if self._has_body else "")
        if emit:
            self.toggled.emit(self._expanded)

    def expanded(self) -> bool:
        return self._expanded

    def toggle(self) -> None:
        if self._has_body:
            self.set_expanded(not self._expanded)

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj is self.head:
            if ev.type() == QEvent.Type.MouseButtonRelease:
                self.toggle()
                return True
            if ev.type() == QEvent.Type.KeyPress and ev.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return,
                                                                    Qt.Key.Key_Enter):
                self.toggle()
                return True
        return False

    def retheme(self, theme: str) -> None:
        self.set_expanded(self._expanded, emit=False)


#: v1.3 (item 3): a visible caption is one line of at most this many characters (the rest: tooltip / Why / guide)
CAPTION_MAX = 100
#: natural breaks, strongest first: (separator, keep its word in the rest)
_BREAKS = (((" — ", False), ("; ", False), (" · ", False)),
           ((": ", False),),
           ((", so ", True), (", which ", True), (", but ", True), (", while ", True)),
           ((", ", False),))


def split_line(text: str, limit: int = CAPTION_MAX) -> tuple[str, str]:
    """v1.3 (item 3): (the one line to show, the rest) of a longer text — its first sentence when that fits, else the
    first sentence cut at its last natural break before `limit` (" — ", "; ", ": " first, then ", so " …); the rest
    goes to a tooltip or a Why.  A text that fits is returned whole with an empty rest."""
    t = " ".join(str(text or "").split())
    if len(t) <= limit:
        return t, ""
    m = re.match(r"(.+?[.!?])\s+(?=\S)", t)
    first = m.group(1) if m else t
    if len(first) <= limit:
        return first, t[len(first):].strip()
    for tier in _BREAKS:
        found = [(m.start(), sep, keep) for sep, keep in tier for m in re.finditer(re.escape(sep), first)
                 if 30 <= m.start() <= limit - 2 and first[:m.start()].count("(") <= first[:m.start()].count(")")]
        if found:                                    # the longest head at this tier, never inside a parenthesis
            i, sep, keep = max(found, key=lambda x: x[0])
            head = first[:i].rstrip(" ,;:—")
            rest = t[i + (2 if keep else len(sep)):].strip()
            head += "." if (head[-1:].isalnum() or head[-1:] in ")%°") else ""
            return head, rest[:1].upper() + rest[1:]
    i = t.rfind(" ", 0, limit - 1)
    return t[:max(i, 30)].rstrip(" ,;:—") + "…", t


_MARK = re.compile(r"\s*\[(ASSUMED|VERIFY|MISSING)\b[^\]]*\]")


def strip_marks(text: str) -> tuple[str, list[str]]:
    """v1.3 (item 3): (the text without its inline [ASSUMED] / [VERIFY] / [MISSING] markers, the markers' words) —
    the words show as badges (`TagLabel`), the full text in the tooltip."""
    t = str(text or "")
    marks = list(dict.fromkeys(m.group(1) for m in _MARK.finditer(t)))
    return _MARK.sub("", t), marks


def set_line(lbl: QLabel, text: str, badge: Optional["TagLabel"] = None, *, rich: bool = False) -> None:
    """v1.3 (item 3): show `text` as one line ≤ 100 characters (`split_line`), its markers as `badge` (hidden when
    none), the whole text in the tooltip.  `rich`: the label is rich text (the shown line is escaped)."""
    clean, marks = strip_marks(text)
    head, rest = split_line(clean)
    lbl.setText(_esc(head) if rich else head)
    lbl.setToolTip(str(text or "") if (rest or marks) else "")
    if badge is not None:
        badge.set_tag(marks[0] if marks else "", "assumed" if marks and marks[0] != "VERIFY" else "verify",
                      clean if marks else "")      # v1.6 work-package: the badge's plain tooltip names what is assumed
        badge.setVisible(bool(marks))


def set_box_text(box, text: str) -> None:
    """v1.3 (item 3): a question box's text — its question as the text, the first sentence of the rest as one line
    under it, the whole explanation behind the box's own *Show Details…* (a QMessageBox)."""
    head, _sep, rest = str(text or "").partition("\n\n")
    if not rest.strip() and "\n" not in head:          # one paragraph: its first line as the question
        head, rest = split_line(head)
    box.setText(head)
    rest = rest.strip()
    if not rest:
        return
    if len(rest) <= 100 and "\n" not in rest:
        box.setInformativeText(rest)
        return
    box.setInformativeText(split_line(rest)[0])
    box.setDetailedText(rest)


class InfoButton(QToolButton):
    """ⓘ — a small button that opens a popover with formatted text (a heading + short paragraphs); for the bases that
    v0.8 printed under the tiles and the view captions."""

    def __init__(self, title: str = "", paragraphs: Sequence[str] = (), *, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "tool")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIconSize(QSize(13, 13))
        self.setAutoRaise(True)
        self._title, self._paras = title, list(paragraphs)
        self.setToolTip(title or "More")
        self.setAccessibleName(title or "More information")
        self.clicked.connect(self.open_popover)
        self._pop: Optional[QFrame] = None
        self.retheme(S.current_theme())

    def set_content(self, title: str, paragraphs: Sequence[str]) -> None:
        self._title, self._paras = title, list(paragraphs)
        self.setToolTip(title or "More")

    def content(self) -> tuple[str, list[str]]:
        return self._title, list(self._paras)

    def open_popover(self) -> QFrame:
        from ..services.plain import split_para
        if self._pop is not None:
            self._pop.close()
            self._pop.deleteLater()
        pop = QFrame(self, Qt.WindowType.Popup)
        pop.setProperty("role", "popover")
        lay = QVBoxLayout(pop)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)
        from .adapters import ui_marks
        if self._title:
            lay.addWidget(label(ui_marks(self._title), "why-heading", wrap=True, parent=pop))
        for p in [q for x in self._paras for q in split_para(ui_marks(x))]:
            lay.addWidget(label(p, "bullet", wrap=True, selectable=True, parent=pop))
        pop.setFixedWidth(340)
        pop.adjustSize()
        g = self.mapToGlobal(self.rect().bottomLeft())
        scr = self.screen().availableGeometry() if self.screen() is not None else None
        x = g.x() - 300
        if scr is not None:
            x = max(scr.left() + 4, min(x, scr.right() - pop.width() - 4))
        pop.move(x, g.y() + 2)
        pop.show()
        self._pop = pop
        return pop

    def retheme(self, theme: str) -> None:
        self.setIcon(I.icon("info", "text_muted", theme=theme))


class LayerChip(QToolButton):
    """'✕ 199 fail' — a status chip that is a button (jumps to the first layer of that kind)."""

    def __init__(self, sev: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "layerchip")
        self.setProperty("status", sev)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setIconSize(QSize(13, 13))
        self._sev = sev
        self.retheme(S.current_theme())

    def set_count(self, n: int, word: str) -> None:
        self.setText(f"{int(n):,} {word}")
        self.setToolTip(f"{int(n):,} {word.upper()} layer(s) — click: the first one")

    def retheme(self, theme: str) -> None:
        parts = T.status_parts(self._sev, theme)
        self.setIcon(I.icon(parts["icon"], color=parts["fill"], theme=theme))


# --------------------------------------------------------------------------- #
# v1.3 (item 5, process rule): one progress bar for every long step
# --------------------------------------------------------------------------- #
class ProgressFeed:
    """Thread-safe latest (fraction, stage text) from a worker; the GUI polls it (`ProgressBar.follow`).
    Call it from any thread: ``feed(0.4, "Timing layer 3 of 8")``."""

    def __init__(self) -> None:
        import threading
        self._lock = threading.Lock()
        self._val: tuple[float, str] = (0.0, "")

    def __call__(self, frac: float, text: str = "") -> None:
        try:
            f = min(1.0, max(0.0, float(frac)))
        except (TypeError, ValueError):
            return
        with self._lock:
            self._val = (max(f, self._val[0]), str(text or self._val[1]))   # never goes backwards

    def get(self) -> tuple[float, str]:
        with self._lock:
            return self._val


class ProgressBar(QWidget):
    """A determinate, animated bar with its stage, the percent and the time left (estimated from the rate so far,
    shown after 5 %); optional *Stop*.  `follow(feed)` polls a `ProgressFeed` every 100 ms until `finish()`."""

    stopRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, *, stoppable: bool = False) -> None:
        super().__init__(parent)
        from PySide6.QtCore import QElapsedTimer, QPropertyAnimation, QTimer
        from PySide6.QtWidgets import QProgressBar
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.stage = QLabel("")
        self.stage.setProperty("role", "caption")
        row.addWidget(self.stage, 1)
        self.pct = QLabel("")
        self.pct.setProperty("role", "caption")
        row.addWidget(self.pct, 0)
        lay.addLayout(row)
        brow = QHBoxLayout()
        brow.setSpacing(8)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        brow.addWidget(self.bar, 1)
        self.stop = Button("Stop", "secondary", icon_name="octagon-x", tooltip="Stops this step; nothing is changed.")
        self.stop.clicked.connect(self.stopRequested)
        self.stop.setVisible(stoppable)
        brow.addWidget(self.stop, 0)
        lay.addLayout(brow)
        self._anim = QPropertyAnimation(self.bar, b"value", self)
        self._anim.setDuration(90)                     # shorter than the 100 ms poll: the bar keeps up
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._feed: Optional[ProgressFeed] = None
        self._frac = 0.0
        self.hide()

    def busy(self, text: str) -> None:
        """A step that cannot count its progress (reading a model): Qt's moving busy bar, no percent."""
        self._timer.stop()
        self._feed = None
        self._anim.stop()
        self.bar.setRange(0, 0)
        self.stage.setText(text)
        self.pct.setText("")
        self.show()

    def start(self, text: str) -> None:
        self._frac = 0.0
        self._anim.stop()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.stage.setText(text)
        self.pct.setText("0 %")
        self._clock.start()
        self.show()

    def set_progress(self, frac: float, text: Optional[str] = None) -> None:
        if not self.isVisible() and not self._clock.isValid():
            self.start(text or "")
        f = min(1.0, max(self._frac, float(frac)))
        self._frac = f
        if text:
            self.stage.setText(text)
        self._anim.stop()
        self._anim.setStartValue(self.bar.value())
        self._anim.setEndValue(int(round(f * 1000)))
        self._anim.start()
        self.pct.setText(f"{f * 100:.0f} %" + self._left(f))

    def _left(self, f: float) -> str:
        el = self._clock.elapsed() / 1000.0 if self._clock.isValid() else 0.0
        if f < 0.05 or el < 1.0 or f >= 1.0:
            return ""
        left = el * (1.0 - f) / f
        return f" · ~{left:.0f} s left" if left < 90 else f" · ~{left / 60:.0f} min left"

    def follow(self, feed: ProgressFeed, text: str) -> None:
        self._feed = feed
        self.start(text)
        self._timer.start()

    def _poll(self) -> None:
        if self._feed is None:
            return
        f, t = self._feed.get()
        self.set_progress(f, t or None)

    def finish(self) -> None:
        self.bar.setRange(0, 1000)
        self._timer.stop()
        self._feed = None
        self._anim.stop()
        self.hide()

    def fraction(self) -> float:
        return self._frac
