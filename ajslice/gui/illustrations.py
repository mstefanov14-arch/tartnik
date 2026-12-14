"""
ajslice.gui.illustrations — small before / after pictures for the options that can leave something of a model out of
a print.

* ``OptionPicture("thin")`` — Slice › *Keep thin features as one trace*: a part drawn with a bar thinner than one trace,
  the bar printed one trace wide (on), the bar left out (off).  Seen from above.
* ``OptionPicture("trim")`` — Optimize for AJ › *Also offer a trimmed design*: a part whose top reaches past the
  critical angle, and the trimmed design cut back to what that angle can build (the lost part dashed).  Seen from the
  side.
* ``OptionPicture("lose")`` (1.9) — Optimize for AJ › *Allow elements that cannot print to be lost*: a part with a wide
  window and a pinhole too small to print; the design offered keeps the window and fills the pinhole (marked dashed,
  lost).  Seen from above.

Each picture is drawn in code from a tiny made-up example (no model, no slice) and says so in its corner and in its
tooltip; it uses the theme's colours and redraws on a theme change.  The words under each panel are painted (short:
the panel's name); the explanation itself is the caption beside the option.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import style as S

#: the panels of each picture: (title painted under the panel)
PANELS = {"thin": ("Drawn", "On", "Off"), "trim": ("Before", "Trimmed"), "lose": ("Model", "Offered")}
#: what the picture's tooltip / accessible description says (it is an illustration, not the user's model)
TIPS = {
    "thin": ("Illustration (a made-up part seen from above): a bar thinner than one trace between two blocks. On: the "
             "bar prints as one trace along its centre, wider than drawn. Off: the bar is left out of the print."),
    "trim": ("Illustration (a made-up part seen from the side): its top reaches out past the critical angle. The "
             "trimmed design is cut back, layer by layer, to what that angle can build; the dashed part is lost."),
    "lose": ("Illustration (a made-up part seen from above): a wide window and a pinhole too small to print. No design "
             "keeps the pinhole open, so the design offered fills it (dashed: lost, and named) and keeps the window."),
}
MARK = "Illustration"
HEIGHT = 84                     # px, the picture's fixed height (the width follows the panel, at most MAX_W)
MAX_W = 300


def _c(hex_color: str, alpha: Optional[int] = None) -> QColor:
    c = QColor(hex_color[:7])
    if alpha is not None:
        c.setAlpha(int(alpha))
    return c


class OptionPicture(QWidget):
    """A before / after picture of `kind` ("thin" | "trim" | "lose"), drawn in code (an illustration)."""

    def __init__(self, kind: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        if kind not in PANELS:
            raise ValueError(f"kind must be one of {sorted(PANELS)} (got {kind!r})")
        self.kind = kind
        self.setObjectName(f"optionPicture_{kind}")
        self.setToolTip(TIPS[kind])
        self.setAccessibleName(f"{MARK}: {' / '.join(PANELS[kind])}")
        self.setAccessibleDescription(TIPS[kind])
        self.setFixedHeight(HEIGHT)
        self.setMinimumWidth(180)
        self.setMaximumWidth(MAX_W)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:                          # noqa: N802 — Qt's name
        return QSize(260, HEIGHT)

    def panels(self) -> tuple[str, ...]:
        return PANELS[self.kind]

    def retheme(self, _theme: str) -> None:
        self.update()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, _ev) -> None:                    # noqa: N802 — Qt's name
        pal = S.pal()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(_c(pal["border"]), 1))
        p.setBrush(QBrush(_c(pal["surface_2"])))
        p.drawRoundedRect(r, 6, 6)
        names = self.panels()
        n = len(names)
        pad, title_h = 8.0, 14.0
        w = (r.width() - pad * (n + 1)) / n
        f = QFont(self.font())
        f.setPixelSize(10)
        p.setFont(f)
        for i, name in enumerate(names):
            cell = QRectF(r.left() + pad + i * (w + pad), r.top() + pad, w, r.height() - 2 * pad - title_h)
            if self.kind == "thin":
                self._thin(p, cell, i, pal)
            elif self.kind == "lose":
                self._lose(p, cell, i, pal)
            else:
                self._trim(p, cell, i, pal)
            p.setPen(_c(pal["text_muted"]))
            p.drawText(QRectF(cell.left(), cell.bottom() + 1, cell.width(), title_h),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, name)
        f.setPixelSize(9)
        f.setItalic(True)
        p.setFont(f)
        p.setPen(_c(pal["text_muted"], 170))
        p.drawText(r.adjusted(0, 1, -5, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, MARK)
        p.end()

    def _thin(self, p: QPainter, cell: QRectF, i: int, pal: dict) -> None:
        """Two blocks joined by a bar thinner than one trace (top view): drawn · printed one trace wide · left out."""
        cy = cell.center().y() + 3
        bw, bh = min(cell.width() * 0.26, 22.0), min(cell.height() * 0.62, 24.0)
        left = QRectF(cell.left() + 2, cy - bh / 2, bw, bh)
        right = QRectF(cell.right() - 2 - bw, cy - bh / 2, bw, bh)
        drawn, printed = _c(pal["text_2"]), _c(pal["deposit"])
        for b in (left, right):
            if i == 0:
                p.setPen(QPen(drawn, 1.2))
                p.setBrush(Qt.BrushStyle.NoBrush)
            else:
                p.setPen(QPen(printed, 1))
                p.setBrush(QBrush(_c(pal["deposit"], 150)))
            p.drawRect(b)
        a, b_ = QPointF(left.right(), cy), QPointF(right.left(), cy)
        if i == 0:                                       # as drawn: a hairline, thinner than one trace
            p.setPen(QPen(drawn, 1.0))
            p.drawLine(a, b_)
        elif i == 1:                                     # on: one trace along the centre, wider than drawn
            p.setPen(QPen(_c(pal["deposit"], 230), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            p.drawLine(a, b_)
            p.setPen(QPen(_c(pal["text_2"], 200), 1.0))
            p.drawLine(a, b_)
        else:                                            # off: left out (shown dashed, as the 2D view shows it)
            p.setPen(QPen(_c(pal["dropped"]), 1.2, Qt.PenStyle.DashLine))
            p.drawLine(a, b_)
            p.setPen(QPen(_c(pal["fail_text"]), 1.4))
            m = QPointF((a.x() + b_.x()) / 2, cy)
            d = 4.0
            p.drawLine(QPointF(m.x() - d, m.y() - d), QPointF(m.x() + d, m.y() + d))
            p.drawLine(QPointF(m.x() - d, m.y() + d), QPointF(m.x() + d, m.y() - d))

    def _lose(self, p: QPainter, cell: QRectF, i: int, pal: dict) -> None:
        """A block with a wide window and a pinhole (top view): as modelled, and as offered — the window kept, the
        pinhole filled and marked lost (dashed)."""
        w, h = min(cell.width() * 0.84, 120.0), min(cell.height() * 0.84, 46.0)
        block = QRectF(cell.center().x() - w / 2, cell.center().y() - h / 2 + 2, w, h)
        win = QRectF(block.left() + w * 0.12, block.top() + h * 0.25, w * 0.42, h * 0.5)
        r = max(1.6, h * 0.07)
        pin = QPointF(block.left() + w * 0.76, block.center().y())
        body = QPainterPath()
        body.addRect(block)
        hole = QPainterPath()
        hole.addRect(win)
        if i == 0:
            hole.addEllipse(pin, r, r)
        shape = body.subtracted(hole)
        p.setPen(QPen(_c(pal["text_2"]), 1.2))
        p.setBrush(QBrush(_c(pal["deposit"], 150)))
        p.drawPath(shape)
        if i == 1:                                       # the pinhole, filled: marked where it was (lost, named)
            p.setPen(QPen(_c(pal["fail_text"]), 1.2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(pin, r + 2.5, r + 2.5)

    def _trim(self, p: QPainter, cell: QRectF, i: int, pal: dict) -> None:
        """A stem with a wide top (side view) on the substrate: as designed, and cut back to the critical angle."""
        base_y = cell.bottom() - 2
        p.setPen(QPen(_c(pal["border_strong"]), 1.5))
        p.drawLine(QPointF(cell.left(), base_y), QPointF(cell.right(), base_y))
        cx = cell.center().x()
        stem_w, stem_h = cell.width() * 0.16, cell.height() * 0.42
        cap_w, cap_h = cell.width() * 0.86, cell.height() * 0.30
        top_y = base_y - stem_h - cap_h
        stem = QRectF(cx - stem_w / 2, base_y - stem_h, stem_w, stem_h)
        cap = QRectF(cx - cap_w / 2, top_y, cap_w, cap_h)
        design = QPainterPath()
        design.addRect(stem)
        design.addRect(cap)
        design = design.simplified()
        fill = _c(pal["deposit"], 150)
        if i == 0:
            p.setPen(QPen(_c(pal["text_2"]), 1.2))
            p.setBrush(QBrush(fill))
            p.drawPath(design)
            p.setPen(QPen(_c(pal["fail_text"]), 1.6))      # the flat underside that cannot print
            y = cap.bottom()
            p.drawLine(QPointF(cap.left(), y), QPointF(stem.left(), y))
            p.drawLine(QPointF(stem.right(), y), QPointF(cap.right(), y))
            return
        # trimmed: from the stem's top corners outward at the critical angle (drawn at 45° here, an illustration)
        rise = cap.height()
        kept = QPolygonF([QPointF(stem.left(), stem.top()), QPointF(stem.left() - rise, cap.top()),
                          QPointF(stem.right() + rise, cap.top()), QPointF(stem.right(), stem.top())])
        kept_path = QPainterPath()
        kept_path.addRect(stem)
        kept_path.addPolygon(kept)
        kept_path = kept_path.simplified()
        lost = design.subtracted(kept_path)
        p.setPen(QPen(_c(pal["fail_text"]), 1.0, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(lost)
        p.setPen(QPen(_c(pal["text_2"]), 1.2))
        p.setBrush(QBrush(fill))
        p.drawPath(kept_path)


__all__ = ["OptionPicture", "PANELS", "TIPS", "MARK"]
