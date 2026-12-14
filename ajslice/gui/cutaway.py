"""
ajslice.gui.cutaway — the cut-away slider for a candidate (v1.3 module, design specification): the design's own section
at any height, the skin drawn as the body and the lattice's posts and struts (the small separate parts of the section)
in the accent colour, with a slider over the layers. It opens at the middle of the lattice (`stack.meta["infill"]`),
else at mid height. A widget the candidate pane embeds; it reads only the candidate's `SectionStack`.
"""
from __future__ import annotations

import math
from typing import Any, Optional

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QSlider, QVBoxLayout, QWidget

from . import tokens as T
from .widgets import label

#: a part of a section whose area-equivalent diameter is at most this many droplets is drawn as a strut / post (the
#: slicer's strut rule calls a section up to 4 droplets across a pillar); bigger parts are the body
STRUT_MAX_DROPLETS = 4.0
DEFAULT_DROPLET_MM = 0.03
CANVAS_MIN_H = 180
CUT_TIP = ("The design's own section at this height: the skin and solid parts as the body, the posts and struts of the "
           "lattice in colour. Drag to move the cut through the layers.")


def _parts(g) -> list:
    if g is None or g.is_empty:
        return []
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def split_section(g, droplet_mm: float = DEFAULT_DROPLET_MM) -> tuple[list, list]:
    """(body parts, strut parts) of a section: the parts no wider (area-equivalent) than STRUT_MAX_DROPLETS droplets
    are the lattice's posts and struts."""
    lim = STRUT_MAX_DROPLETS * float(droplet_mm)
    body, struts = [], []
    for p in _parts(g):
        (struts if 2.0 * math.sqrt(p.area / math.pi) <= lim else body).append(p)
    return body, struts


class _Canvas(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.section = None
        self.bounds = None
        self.droplet_mm = DEFAULT_DROPLET_MM
        self.theme = T.DEFAULT_THEME
        self.setMinimumHeight(CANVAS_MIN_H)
        self.setToolTip(CUT_TIP)

    def paintEvent(self, ev) -> None:
        from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = T.palette(self.theme)
        p.fillRect(self.rect(), QColor(pal["viewport_bottom"][:7]))
        if self.section is None or self.bounds is None:
            p.end()
            return
        x0, y0, x1, y1 = self.bounds
        pad = 8.0
        w, h = max(1.0, self.width() - 2 * pad), max(1.0, self.height() - 2 * pad)
        sc = min(w / max(x1 - x0, 1e-9), h / max(y1 - y0, 1e-9))
        ox, oy = pad + (w - sc * (x1 - x0)) / 2.0, pad + (h - sc * (y1 - y0)) / 2.0

        def pt(x, y):
            return QPointF(ox + (x - x0) * sc, oy + (y1 - y) * sc)

        def path_of(polys):
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.OddEvenFill)
            for poly in polys:
                for ring in [poly.exterior, *poly.interiors]:
                    c = list(ring.coords)
                    if len(c) < 3:
                        continue
                    path.moveTo(pt(*c[0]))
                    for xy in c[1:]:
                        path.lineTo(pt(*xy))
                    path.closeSubpath()
            return path
        body, struts = split_section(self.section, self.droplet_mm)
        dep = QColor(pal["deposit"][:7])
        fill = QColor(dep)
        fill.setAlpha(150)
        p.setPen(QPen(dep, 1.0))
        p.setBrush(fill)
        p.drawPath(path_of(body))
        acc = QColor(pal["accent_text"][:7])
        p.setPen(QPen(acc, 1.0))
        p.setBrush(acc)
        p.drawPath(path_of(struts))
        p.end()


class CutawayView(QWidget):
    """A section at any height through a candidate's design, the lattice's posts and struts visible; `layerChanged(k)`
    when the slider moves."""

    layerChanged = Signal(int)

    def __init__(self, stack: Any = None, *, theme: str = T.DEFAULT_THEME, droplet_mm: Optional[float] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.stack = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.canvas = _Canvas(self)
        self.canvas.theme = theme
        if droplet_mm:
            self.canvas.droplet_mm = float(droplet_mm)
        lay.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setToolTip(CUT_TIP)
        self.slider.valueChanged.connect(self._moved)
        self.caption = label("", "caption")
        row.addWidget(label("Cut", "caption"))
        row.addWidget(self.slider, 1)
        row.addWidget(self.caption)
        lay.addLayout(row)
        if stack is not None:
            self.set_stack(stack)

    # ------------------------------------------------------------------ data
    def set_stack(self, stack: Any) -> None:
        """Show `stack` (a `contracts.SectionStack`), cut at the middle of its lattice (else at mid height)."""
        import shapely
        self.stack = stack
        n = int(getattr(stack, "n_layers", 0) or 0)
        secs = [g for g in (stack.sections if stack is not None else []) if g is not None and not g.is_empty]
        self.canvas.bounds = shapely.union_all(secs[:: max(1, len(secs) // 40)] + secs[-1:]).bounds if secs else None
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.blockSignals(False)
        self.set_layer(self.default_layer())

    def default_layer(self) -> int:
        """The middle of the lattice's own layers (posts and struts, below the closing under the top), else mid height."""
        st = self.stack
        n = int(getattr(st, "n_layers", 0) or 0)
        info = ((getattr(st, "meta", None) or {}).get("infill") or {}) if st is not None else {}
        span = info.get("lattice_body_layers") or info.get("lattice_layers")
        if span and len(span) == 2 and span[1] >= span[0]:
            return int((int(span[0]) + int(span[1])) // 2)
        return max(0, n // 2)

    def set_layer(self, k: int) -> None:
        if self.stack is None:
            return
        k = int(min(max(int(k), 0), max(0, self.stack.n_layers - 1)))
        if self.slider.value() != k:
            self.slider.setValue(k)                       # (→ _moved)
        else:
            self._moved(k)

    def layer(self) -> int:
        return int(self.slider.value())

    def strut_parts(self, k: Optional[int] = None) -> list:
        """The posts and struts drawn at layer `k` (default: the current one)."""
        if self.stack is None:
            return []
        k = self.layer() if k is None else int(k)
        return split_section(self.stack.sections[k], self.canvas.droplet_mm)[1]

    def set_theme(self, theme: str) -> None:
        self.canvas.theme = theme
        self.canvas.update()

    # ------------------------------------------------------------------ internals
    def _moved(self, k: int) -> None:
        st = self.stack
        if st is None or not st.n_layers:
            return
        self.canvas.section = st.sections[int(k)]
        z = st.z_mm[int(k)] if len(st.z_mm) > int(k) else (int(k) + 0.5) * float(st.layer_height_mm)
        n_s = len(split_section(self.canvas.section, self.canvas.droplet_mm)[1])
        self.caption.setText(f"z {z * 1000:,.0f} µm · {n_s:,} struts")
        self.canvas.update()
        self.layerChanged.emit(int(k))


__all__ = ["CutawayView", "split_section", "STRUT_MAX_DROPLETS"]
