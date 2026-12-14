"""
ajslice.gui.view2d — the 2D layer view of the workspace (v0.8): pyqtgraph, equal aspect, µm axes.

The native version of `preview.frames.LayerSweep.frame` (+ the overlays of `preview.explain_view.explain_png`):

* layer k's deposits — paths as their polylines (bulges expanded), pillar Arcs as the 350° rings the .lsp draws — each
  in its status colour on that layer (`frames.index_flags` / `column_status` / `path_status`; a printable path in its
  kind colour, as the frame does);
* layer k − 1's deposits dashed (`layer_below`); layer k's slice section dotted; what the min-trace filter removed grey
  dashed and faintly filled ("not printed (narrower than the min trace)"); the calibration square dashed;
* every WARN / FAIL flag of layer k as an × with its code (one label where labels would collide);
* on an INFO / WARN / FAIL layer the explanation of `explain(k)["ex"]`: layer k − 1's cross-section filled grey, the
  reach limit (that section grown by `allowed_step_um`) dashed green, the overhang spots filled red, ringed and
  numbered 1, 2, … as in the inspector;
* "nothing printed on this layer" in the middle when that is the case.

View options (toolbar toggles): layer k − 1 · removed contours · bead width (paths stroked at the printed line width
`profile.line_width_mm` — with a width table at the bead width of the stack under each path,
`coverage.bead_layers` — pillar Arcs as the discs they print, `model.printed_arc_radius_for`) · print order (`lisp.order.layer_entities`: travel dashed,
the visiting order numbered) · ruler (drag to measure, µm) · cursor read-out (x, y µm).

The frame is the whole plan's (`frames.plan_bounds`, 6 % margin): scrubbing never jumps or rescales.  Mouse: left drag
pan (ruler off) · wheel zoom · double-click fit.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

from . import tokens as T
from . import viewdata as VD
from .view3d import NARROW_PANE_PX, LEGEND_MAX_FRAC, Caption, Chip, Legend, html_esc

MAX_CODE_LABELS = 24        # code labels per layer (every flagged spot keeps its ×; ours)
MAX_ORDER_LABELS = 400      # visiting-order numbers drawn per layer (all travel legs are drawn)


def _qc(hex_color: str, alpha: Optional[float] = None) -> QtGui.QColor:
    c = QtGui.QColor(hex_color[:7])
    if alpha is not None:
        c.setAlphaF(float(alpha))
    return c


def _pen(color: str, width: float = 1.0, *, alpha: Optional[float] = None, dash: Optional[Sequence[float]] = None,
         cosmetic: bool = True, cap=Qt.PenCapStyle.RoundCap) -> QtGui.QPen:
    p = QtGui.QPen(_qc(color, alpha), float(width))
    p.setCosmetic(cosmetic)
    p.setCapStyle(cap)
    p.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if dash:
        p.setDashPattern(list(dash))
    return p


def close_plots(root: QtWidgets.QWidget) -> int:
    """Teardown: close every pyqtgraph view in `root` (root included) while its scene and the application live.
    pyqtgraph's own close takes the plot's axes and view box out of the scene before it clears the scene; a scene left
    to `~QGraphicsScene` deletes those QGraphicsWidgets itself, and under PySide6 that can crash (seen at interpreter
    exit). The view boxes' context menus (parentless QMenus) are deleted with them. Returns the number of views
    closed; a view already closed is skipped."""
    from shiboken6 import isValid
    views = [root] if isinstance(root, pg.GraphicsView) else []
    views += [v for v in root.findChildren(pg.GraphicsView)]
    n = 0
    for v in views:
        if not isValid(v) or getattr(v, "closed", False):
            continue
        menus = []
        for vb in [it for it in v.scene().items() if isinstance(it, pg.ViewBox)]:
            if getattr(vb, "menu", None) is not None and isValid(vb.menu):
                menus.append(vb.menu)
        v.close()
        for m in menus:
            m.deleteLater()
        n += 1
    return n


def lines_path(lines: Sequence[np.ndarray], closed: bool = False) -> QtGui.QPainterPath:
    """One QPainterPath of polylines (µm), NaN-separated → fast arrayToQPath."""
    if not lines:
        return QtGui.QPainterPath()
    if closed:
        lines = [np.vstack([a, a[:1]]) if len(a) and not np.allclose(a[0], a[-1]) else a for a in lines]
    x, y = VD.concat_nan(lines)
    if not len(x):
        return QtGui.QPainterPath()
    return pg.arrayToQPath(x, y, connect="finite")


def polys_path(polys: Sequence[Sequence[np.ndarray]]) -> QtGui.QPainterPath:
    """Filled polygons with holes (odd-even), each [exterior, *holes] in µm."""
    path = QtGui.QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    for rings in polys:
        for ring in rings:
            if len(ring) < 3:
                continue
            path.addPolygon(QtGui.QPolygonF([QPointF(float(x), float(y)) for x, y in ring]))
            path.closeSubpath()
    return path


def shapely_rings(geom: Any) -> list[list[np.ndarray]]:
    """[[exterior, *holes]] in µm of every polygon in a shapely geometry."""
    out = []
    for poly in VD.polys_of(geom):
        rings = [np.asarray(poly.exterior.coords) * 1000.0] + [np.asarray(r.coords) * 1000.0 for r in poly.interiors]
        out.append(rings)
    return out


class _Axis(pg.AxisItem):
    """µm ticks with thousands separators and the minus sign (no SI prefix)."""

    def __init__(self, orientation, **kw):
        super().__init__(orientation, **kw)
        self.enableAutoSIPrefix(False)

    def tickStrings(self, values, scale, spacing):
        nd = 0 if spacing >= 1 else max(0, int(math.ceil(-math.log10(max(spacing, 1e-9)))))
        return [VD.fmt_num(v * scale, nd) for v in values]


class _ViewBox(pg.ViewBox):
    """Equal aspect, no context menu, double-click = fit, left drag = ruler when the ruler tool is on."""

    def __init__(self, owner: "LayerView"):
        super().__init__(enableMenu=False, lockAspect=True)
        self.owner = owner

    def mouseClickEvent(self, ev):
        if ev.double() and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self.owner.fit()
            return
        if ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            return
        super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if self.owner.ruler_on and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            a = self.mapSceneToView(ev.buttonDownScenePos())
            b = self.mapSceneToView(ev.scenePos())
            self.owner.set_ruler((a.x(), a.y()), (b.x(), b.y()))
            return
        self.owner._user_view = True
        super().mouseDragEvent(ev, axis)

    def wheelEvent(self, ev, axis=None):
        self.owner._user_view = True
        super().wheelEvent(ev, axis)


class _Canvas(pg.PlotWidget):
    """The plot widget with the viewport's vertical fade painted behind the scene."""

    def __init__(self, owner: "LayerView", vb: _ViewBox):
        super().__init__(viewBox=vb, background=None,
                         axisItems={"bottom": _Axis("bottom"), "left": _Axis("left")})
        self.owner = owner
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)

    def drawBackground(self, painter, rect):
        pal = self.owner.pal
        painter.save()
        painter.resetTransform()
        r = self.viewport().rect()
        g = QtGui.QLinearGradient(0, 0, 0, max(1, r.height()))
        g.setColorAt(0.0, _qc(pal["viewport_top"]))
        g.setColorAt(1.0, _qc(pal["viewport_bottom"]))
        painter.fillRect(r, g)
        painter.restore()

    def keyPressEvent(self, ev):             # the workspace owns the keys
        ev.ignore()


class GridItem(pg.GraphicsObject):
    """The plot grid: minor / major lines (1 / 2 / 5 × 10ⁿ µm, majors ≥ 70 px apart), painted from the view range —
    a few dozen cosmetic lines (pyqtgraph's axis grid cost ~18 ms a frame here)."""

    def __init__(self, owner: "LayerView"):
        super().__init__()
        self.owner = owner
        self.setZValue(-100)

    def boundingRect(self):
        vb = self.getViewBox()
        return vb.viewRect() if vb is not None else QRectF()

    def paint(self, p: QtGui.QPainter, *args):
        vb = self.getViewBox()
        if vb is None:
            return
        r = vb.viewRect()
        w_px = max(1.0, vb.width())
        um_per_px = r.width() / w_px
        major = VD.nice_step(um_per_px * 70.0, 1)
        minor = major / 5.0 if major / 5.0 / um_per_px >= 14 else (major / 2.0 if major / 2.0 / um_per_px >= 14 else 0)
        c = self.owner.colors
        for step, col in ((minor, c["grid_minor"]), (major, c["grid_major"])):
            if not step:
                continue
            path = QtGui.QPainterPath()
            x = math.floor(r.left() / step) * step
            while x <= r.right():
                if step is major or abs(x / major - round(x / major)) > 1e-6:
                    path.moveTo(x, r.top())
                    path.lineTo(x, r.bottom())
                x += step
            y = math.floor(r.top() / step) * step
            while y <= r.bottom():
                if step is major or abs(y / major - round(y / major)) > 1e-6:
                    path.moveTo(r.left(), y)
                    path.lineTo(r.right(), y)
                y += step
            p.setPen(_pen(col, 1.0, cap=Qt.PenCapStyle.FlatCap))
            p.drawPath(path)


class ScreenLayer(pg.GraphicsObject):
    """Fixed-size annotations at data points, painted in device space: flag ×, spot rings + numbers, code labels,
    print-order numbers, the ruler label.  Labels that would overlap an earlier (more important) one are skipped."""

    def __init__(self, owner: "LayerView"):
        super().__init__()
        self.owner = owner
        self.marks: list[dict] = []           # x, y, kind ('x' | 'spot' | 'start' | 'from'), sev
        self.labels: list[dict] = []          # x, y, text, role ('code' | 'spot' | 'order' | 'extra' | 'ruler'), sev, prio
        self._rect = QRectF(-1e9, -1e9, 2e9, 2e9)
        self.hud: list[QRectF] = []           # HUD widgets in viewport coordinates (labels keep clear)
        self.setZValue(50)

    def set_content(self, marks, labels):
        self.marks, self.labels = list(marks), sorted(labels, key=lambda d: d.get("prio", 9))
        self.update()

    def boundingRect(self):
        vb = self.getViewBox()
        if vb is not None:
            return vb.viewRect()
        return self._rect

    def paint(self, p: QtGui.QPainter, *args):
        if not self.marks and not self.labels:
            return
        tr = p.transform()
        p.save()
        p.resetTransform()
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        pal, c = self.owner.pal, self.owner.colors
        for m in self.marks:
            q = tr.map(QPointF(m["x"], m["y"]))
            kind = m["kind"]
            if kind == "x":
                col = _qc(c[m.get("sev", "fail")])
                p.setPen(_pen(c["viewport_bottom"], 4.0, cap=Qt.PenCapStyle.RoundCap))
                for dx, dy in ((5, 5), (5, -5)):
                    p.drawLine(QPointF(q.x() - dx, q.y() - dy), QPointF(q.x() + dx, q.y() + dy))
                p.setPen(QtGui.QPen(col, 2.0))
                for dx, dy in ((5, 5), (5, -5)):
                    p.drawLine(QPointF(q.x() - dx, q.y() - dy), QPointF(q.x() + dx, q.y() + dy))
            elif kind == "spot":
                p.setPen(QtGui.QPen(_qc(c["fail"]), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, 9.0, 9.0)
            elif kind == "start":
                p.setPen(QtGui.QPen(_qc(c["viewport_bottom"]), 1.0))
                p.setBrush(_qc(c["travel"]))
                p.drawEllipse(q, 2.6, 2.6)
            elif kind == "from":
                p.setPen(QtGui.QPen(_qc(c["travel"]), 1.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, 5.0, 5.0)
            elif kind == "nozzle":                       # v1.0 print playback: the nozzle
                ac = _qc(pal["accent"])
                p.setPen(QtGui.QPen(_qc(c["viewport_bottom"]), 4.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, 8.0, 8.0)
                p.setPen(QtGui.QPen(ac, 2.0))
                p.drawEllipse(q, 8.0, 8.0)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(ac)
                p.drawEllipse(q, 2.6, 2.6)
            elif kind == "ruler_end":
                p.setPen(QtGui.QPen(_qc(c["measure"]), 1.5))
                p.drawLine(QPointF(q.x() - 5, q.y()), QPointF(q.x() + 5, q.y()))
                p.drawLine(QPointF(q.x(), q.y() - 5), QPointF(q.x(), q.y() + 5))
        placed: list[QRectF] = [QRectF(h) for h in self.hud]
        fonts = {"code": T.qfont("code"), "spot": T.qfont("caption"), "order": T.qfont("caption"),
                 "extra": T.qfont("caption"), "ruler": T.qfont("numeric_s")}
        fonts["code"].setWeight(QtGui.QFont.Weight.DemiBold)
        fonts["spot"].setWeight(QtGui.QFont.Weight.Bold)
        vr = QRectF(p.viewport()) if p.viewport().isValid() else QRectF(0, 0, 1e5, 1e5)
        for lab in self.labels:
            q = tr.map(QPointF(lab["x"], lab["y"]))
            role = lab["role"]
            f = fonts.get(role, fonts["code"])
            fm = QtGui.QFontMetricsF(f)
            text = lab["text"]
            tw, th = fm.horizontalAdvance(text) + 8, fm.height() + 2
            if role == "spot":
                r = QRectF(q.x() + 7, q.y() - th - 5, max(tw, th), th)
            elif role == "order":
                r = QRectF(q.x() + 3, q.y() - th - 1, tw - 2, th - 2)
            elif role == "ruler":
                r = QRectF(q.x() - tw / 2, q.y() - th - 8, tw, th)
            else:
                r = QRectF(q.x() + 8, q.y() + 4, tw, th)
            if not vr.adjusted(-40, -40, 40, 40).contains(q):
                continue
            # inside the plot: flip to the other side of the point rather than clip at an edge
            inner = vr.adjusted(3, 3, -3, -3)
            if r.right() > inner.right():
                r.moveRight(min(inner.right(), q.x() - 8))
            if r.left() < inner.left():
                r.moveLeft(inner.left())
            if r.bottom() > inner.bottom():
                r.moveBottom(min(inner.bottom(), q.y() - 4))
            if r.top() < inner.top():
                r.moveTop(inner.top())
            if role != "ruler" and any(r.intersects(o) for o in placed):
                continue
            placed.append(r.adjusted(-1, -1, 1, 1))
            p.setFont(f)
            if role == "spot":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(_qc(c["fail"]))
                p.drawRoundedRect(r, 3, 3)
                p.setPen(_qc(pal["on_accent"]))
            elif role == "order":
                bg = _qc(c["viewport_bottom"], 0.78)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(bg)
                p.drawRoundedRect(r, 2, 2)
                p.setPen(_qc(c["travel"]))
            elif role == "ruler":
                p.setPen(QtGui.QPen(_qc(c["measure"]), 1))
                p.setBrush(_qc(pal["surface_1"], 0.92))
                p.drawRoundedRect(r, 3, 3)
                p.setPen(_qc(pal["text"]))
            else:
                sev = lab.get("sev", "fail")
                col = c[sev] if sev in c else c["fail"]
                p.setPen(QtGui.QPen(_qc(col), 1))
                p.setBrush(_qc(c["viewport_bottom"], 0.86))
                p.drawRoundedRect(r, 3, 3)
                p.setPen(_qc(pal[{"warn": "warn_text", "fail": "fail_text"}.get(sev, "text_2")]))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()


class LayerView(QtWidgets.QWidget):
    """The 2D layer view (see the module docstring)."""

    cursorMoved = QtCore.Signal(float, float)
    optionsChanged = QtCore.Signal()

    OPTIONS = ("below", "removed", "bead", "order", "ruler", "cursor")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wsLayerView")
        self.theme = T.DEFAULT_THEME
        self.pal = T.palette(self.theme)
        self.colors = VD.view_colors(self.theme)
        self.pd: Optional[VD.PlanData] = None
        self.k = 0
        self.ex: Optional[dict] = None
        self.opts = {"below": True, "removed": True, "bead": False, "order": False, "ruler": False, "cursor": True}
        self.ruler: Optional[tuple] = None
        self._user_view = False
        self.vb = _ViewBox(self)
        self.canvas = _Canvas(self, self.vb)
        self.plot = self.canvas.getPlotItem()
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.grid = GridItem(self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        self.vb.addItem(self.grid, ignoreBounds=True)
        self.group = pg.ItemGroup()
        self.vb.addItem(self.group, ignoreBounds=True)
        self.xgroup = pg.ItemGroup()              # the explanation overlays (updated on their own)
        self.vb.addItem(self.xgroup, ignoreBounds=True)
        self.ogroup = pg.ItemGroup()              # the print-order overlay
        self.vb.addItem(self.ogroup, ignoreBounds=True)
        self.pgroup = pg.ItemGroup()              # v1.0 print playback: beads, travel, coverage, layers below
        self.vb.addItem(self.pgroup, ignoreBounds=True)
        self.screen = ScreenLayer(self)
        self.vb.addItem(self.screen, ignoreBounds=True)
        self.ruler_item = QtWidgets.QGraphicsPathItem()
        self.ruler_item.setZValue(40)
        self.vb.addItem(self.ruler_item, ignoreBounds=True)
        # HUD
        self.chip = Chip("Layer 2D", self)
        self.legend = Legend(self)
        self.legend.changed.connect(self.layout_hud)
        self.caption = Caption(self)
        self.caption.changed.connect(lambda: self.layout_hud() if not self._in_layout else None)
        self.readout = QtWidgets.QLabel(self)
        self.readout.setObjectName("wsReadout")
        self.readout.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.message = QtWidgets.QLabel(self)
        self.message.setObjectName("wsMessage")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.message.setVisible(False)
        self.covchip = QtWidgets.QLabel(self)
        self.covchip.setProperty("role", "covchip")
        self.covchip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.covchip.setVisible(False)
        self.print_on = False
        self._tl = None
        self._ps = 0.0
        self._pdone = 0
        self._pitems: dict = {}
        self._pbelow: list = []
        self._cov = None
        self._cov_on = True
        self._pmarks: list = []
        self._print_caption: list = []
        self.canvas.scene().sigMouseMoved.connect(self._mouse_moved)
        self.vb.sigResized.connect(self.layout_hud)
        self._marks: list = []
        self._labels: list = []
        self._xmarks: list = []
        self._xlabels: list = []
        self._omarks: list = []
        self._olabels: list = []
        self.last_ms = 0.0
        self.set_theme(self.theme)

    # ------------------------------------------------------------------ data
    def set_plan(self, pd: Optional[VD.PlanData], keep_view: bool = False):
        """A new plan (keep_view: the same plan re-shown — the user's pan / zoom stays)."""
        self.pd = pd
        self.k = 0
        self.ex = None
        self.ruler = None
        self._draw_ruler()
        if not (keep_view and self._user_view):
            self.fit()
        self.redraw()

    def fit(self):
        self._user_view = False
        if self.pd is None:
            return
        x0, x1, y0, y1 = self.pd.bounds_um
        self.vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.0)

    def set_layer(self, k: int):
        self.k = int(k)
        self.ex = None
        self.redraw()

    def set_explain(self, ex: Optional[dict]):
        """The explanation of the layer on screen (or None) — redraws only its overlays."""
        self.ex = ex
        self._draw_explain()
        self._update_screen()
        self._update_text()

    def set_option(self, name: str, on: bool):
        if name not in self.opts:
            raise KeyError(name)
        self.opts[name] = bool(on)
        if name == "ruler":
            self.canvas.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
            if not on:
                self.ruler = None
                self._draw_ruler()
        if name == "cursor":
            self.readout.setVisible(bool(on) and self.readout.text() != "")
        if name in ("below", "removed", "bead"):
            self.redraw()
        elif name == "order":
            self._draw_order()
            self._update_screen()
            self._update_text()
        self.optionsChanged.emit()

    def option(self, name: str) -> bool:
        return bool(self.opts[name])

    @property
    def ruler_on(self) -> bool:
        return bool(self.opts["ruler"])

    # ----------------------------------------------------------------- theme
    def set_theme(self, theme: str):
        self.theme = theme
        self.pal = T.palette(theme)
        self.colors = VD.view_colors(theme)
        pal = self.pal
        for name in ("bottom", "left"):
            ax = self.plot.getAxis(name)
            ax.setPen(_pen(pal["border_strong"], 1.0))
            ax.setTextPen(_qc(pal["text_muted"]))
            ax.setStyle(tickFont=T.qfont("numeric_s"), tickLength=-5, tickTextOffset=6)
            lab = "x (µm)" if name == "bottom" else "y (µm)"
            ax.setLabel(lab, color=pal["text_muted"][:7], **{"font-size": "11px"})
        self.grid.update()
        self.legend.set_palette(pal, theme)
        self.caption.set_palette(pal, self.colors)
        self.ruler_item.setPen(_pen(self.colors["measure"], 1.6))
        # pyqtgraph's GraphicsView caches its background (CacheBackground): drop the cached fade, or the old theme's
        # background stays until the next resize
        self.canvas.resetCachedContent()
        self.canvas.viewport().update()
        self.redraw()

    # ------------------------------------------------------------------ draw
    def _add(self, group, path: QtGui.QPainterPath, pen: Optional[QtGui.QPen], brush=None, z: float = 0.0):
        if path.isEmpty():
            return None
        it = QtWidgets.QGraphicsPathItem(path)
        it.setPen(pen if pen is not None else QtGui.QPen(Qt.PenStyle.NoPen))
        it.setBrush(brush if brush is not None else QtGui.QBrush(Qt.BrushStyle.NoBrush))
        it.setZValue(z)
        it.setParentItem(group)
        return it

    @staticmethod
    def _clear(group):
        for ch in list(group.childItems()):
            ch.setParentItem(None)
            sc = ch.scene()
            if sc is not None:
                sc.removeItem(ch)

    def ink_colors(self, k: int) -> dict:
        """The colours layer k's deposits are drawn in: the view's own, or (1.9, rows C2 / C3: a plan of several
        inks, `inkplan.InkPlanData`) its printable deposits in the colour of the ink that prints the layer — flagged
        deposits keep their WARN / FAIL colours.  A single-ink plan gets `self.colors` itself (drawn as before)."""
        ink = getattr(self.pd, "ink", None) if self.pd is not None else None
        col = ink.color_at(k, self.colors) if ink is not None else None
        if col is None:
            return self.colors
        c = dict(self.colors)
        c["ok"] = c["wall"] = c["outline"] = c["deposit"] = col
        c["fill"] = VD.mix(col, self.colors["viewport_bottom"], 0.25)
        c["frame"] = VD.mix(col, self.colors["viewport_bottom"], 0.45)
        return c

    def redraw(self):
        import time
        t0 = time.perf_counter()
        self._clear(self.group)
        self._marks, self._labels = [], []
        pd = self.pd
        if pd is None or pd.n == 0:
            self._draw_explain()
            self._draw_order()
            self._update_screen()
            self._update_text()
            return
        k = pd.clamp(self.k)
        g = pd.layer(k)
        c = self.ink_colors(k)
        lw_um = float(pd.profile.line_width_mm) * 1000.0
        # calibration square (clipped by the view when the structure is small)
        cb = pd.cal_box_um()
        if cb:
            h = cb / 2.0
            sq = QtGui.QPainterPath()
            sq.addRect(QRectF(-h, -h, cb, cb))
            self._add(self.group, sq, _pen(c["cal_box"], 1.0, dash=(5, 4)), z=1)
        # layer k's slice section (dotted)
        if g.section:
            self._add(self.group, lines_path(g.section, closed=True), _pen(c["section"], 1.0, dash=(1, 3)), z=2)
        # removed contours
        if self.opts["removed"] and g.dropped:
            path = polys_path(g.dropped)
            self._add(self.group, path, None, QtGui.QBrush(_qc(c["dropped"], 0.12)), z=3)
            self._add(self.group, path, _pen(c["dropped"], 1.1, dash=(4, 2.5)), z=4)
        # layer k − 1, dashed
        if self.opts["below"] and k > 0:
            gb = pd.layer(k - 1)
            lines = gb.lines()
            if lines:
                cb = c["layer_below"]
                if getattr(pd, "ink", None) is not None:      # 1.9 (C2): in its own ink's colour, dimmed
                    cb = VD.mix(self.ink_colors(k - 1)["deposit"], self.colors["layer_below"], 0.4)
                self._add(self.group, lines_path(lines), _pen(cb, 1.0, alpha=0.85, dash=(3, 2)), z=6)
        # bead width (printed footprint) under the centrelines
        if self.opts["bead"]:
            for key, lines in g.paths.items():
                col = c[key] if key in c else c["wall"]
                # each bead at its own width (the stack height under it); one group per width, in drawing order
                ws = g.path_w.get(key) or [lw_um] * len(lines)
                by_w: dict = {}
                for ln, w in zip(lines, ws):
                    by_w.setdefault(w, []).append(ln)
                for w, group in by_w.items():
                    pen = _pen(col, w, alpha=0.30, cosmetic=False)
                    self._add(self.group, lines_path(group), pen, z=8)
            by_st: dict = {}
            for (x, y, r, st) in g.discs:
                by_st.setdefault(st, QtGui.QPainterPath()).addEllipse(QPointF(x, y), r, r)
            for st, path in by_st.items():
                self._add(self.group, path, None, QtGui.QBrush(_qc(c[st], 0.28)), z=8)
            if g.ref:                               # the reference set's drop and wall at their printed size
                rp = QtGui.QPainterPath()
                for (x, y, r) in g.ref_discs:
                    rp.addEllipse(QPointF(x, y), r, r)
                self._add(self.group, rp, None, QtGui.QBrush(_qc(c["ref_set"], 0.28)), z=8)
                self._add(self.group, lines_path(g.ref[1:]),
                          _pen(c["ref_set"], g.ref_wall_w or lw_um, alpha=0.30, cosmetic=False), z=8)
        # left-out drops (growth matching): not printed
        if g.left_out:
            self._add(self.group, lines_path(g.left_out), _pen(c["dropped"], 1.0, dash=(2, 2)), z=9)
        # the deposits of layer k (dimmed under the printed beads in Print mode)
        da = 0.35 if self.print_on else None
        for st, lines in g.arcs.items():
            self._add(self.group, lines_path(lines), _pen(c[st], 1.4, alpha=da), z=10)
        for key, lines in g.paths.items():
            col = c[key] if key in c else c["wall"]
            self._add(self.group, lines_path(lines), _pen(col, 2.0 if key in ("warn", "fail") else 1.3, alpha=da), z=10)
        if g.ref:                                   # the reference pillar and wall beside the part, in their colour
            self._add(self.group, lines_path(g.ref), _pen(c["ref_set"], 1.4, alpha=da), z=10)
        for (x, y, n) in g.extra:
            self._labels.append(dict(x=x, y=y, text=f"×{n}", role="extra", prio=6))
        # flags of the layer
        marks = pd.flag_marks(k)
        for i, m in enumerate(marks):
            self._marks.append(dict(x=m["x"], y=m["y"], kind="x", sev=m["sev"]))
            if i < MAX_CODE_LABELS:
                # v1.6: the kind in words ("column lean"), not the code's name
                self._labels.append(dict(x=m["x"], y=m["y"], text=", ".join(VD.code_words(m["codes"])), role="code",
                                         sev=m["sev"], prio=2))
        self._draw_order()
        self._draw_explain()
        self._update_screen()
        self._update_text()
        self.last_ms = (time.perf_counter() - t0) * 1000.0

    def _draw_order(self):
        self._clear(self.ogroup)
        self._omarks, self._olabels = [], []
        pd = self.pd
        if pd is None or not self.opts["order"] or pd.n == 0:
            return
        o = pd.order(pd.clamp(self.k))
        c = self.colors
        legs = o["legs"]
        if legs:
            path = QtGui.QPainterPath()
            for (x0, y0, x1, y1) in legs:
                if abs(x1 - x0) < 1e-9 and abs(y1 - y0) < 1e-9:
                    continue
                path.moveTo(x0, y0)
                path.lineTo(x1, y1)
            self._add(self.ogroup, path, _pen(c["travel"], 1.2, alpha=0.9, dash=(4, 3)), z=12)
        self._omarks.append(dict(x=o["from_xy"][0], y=o["from_xy"][1], kind="from"))
        for i, (x, y) in enumerate(o["starts"], 1):
            self._omarks.append(dict(x=x, y=y, kind="start"))
            if i <= MAX_ORDER_LABELS:
                self._olabels.append(dict(x=x, y=y, text=str(i), role="order", prio=5 + i * 1e-6))

    def _draw_explain(self):
        self._clear(self.xgroup)
        self._xmarks, self._xlabels = [], []
        pd, exd = self.pd, self.ex
        if pd is None or not exd:
            return
        ex = exd.get("ex") if isinstance(exd, dict) else None
        if ex is None:
            return
        c = self.colors
        below = getattr(ex, "below", None)
        if below is not None:
            rings = shapely_rings(below)
            if rings:
                path = polys_path(rings)
                self._add(self.xgroup, path, _pen(c["layer_below"], 0.8, alpha=0.6),
                          QtGui.QBrush(_qc(c["layer_below"], 0.16)), z=5)
        reach = pd.reach_limit(pd.clamp(self.k), ex)
        if reach is not None:
            rr = [r for poly in shapely_rings(reach) for r in poly]
            self._add(self.xgroup, lines_path(rr, closed=True), _pen(c["ok"], 1.2, dash=(5, 3)), z=7)
        from ..preview.explain_view import ordered_spots
        spots = ordered_spots(ex)
        polys = []
        for s in spots:
            polys += shapely_rings(getattr(s, "polygon", None))
        if polys:
            path = polys_path(polys)
            self._add(self.xgroup, path, _pen(c["fail"], 0.9, alpha=0.9), QtGui.QBrush(_qc(c["fail"], 0.24)), z=7.5)
        for i, s in enumerate(spots, 1):
            x, y = float(s.xy_mm[0]) * 1000.0, float(s.xy_mm[1]) * 1000.0
            self._xmarks.append(dict(x=x, y=y, kind="spot"))
            self._xlabels.append(dict(x=x, y=y, text=str(i), role="spot", prio=1 + i * 1e-6))

    def _update_screen(self):
        rmarks, rlabels = [], []
        if self.ruler is not None:
            (a, b) = self.ruler
            rmarks = [dict(x=a[0], y=a[1], kind="ruler_end"), dict(x=b[0], y=b[1], kind="ruler_end")]
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            nd = VD.nd_for(self.pd.span_um if self.pd else d)
            txt = (f"{VD.fmt_um(d, nd)}  (Δx {VD.fmt_num(b[0] - a[0], nd)}, Δy {VD.fmt_num(b[1] - a[1], nd)})")
            rlabels = [dict(x=(a[0] + b[0]) / 2, y=(a[1] + b[1]) / 2, text=txt, role="ruler", prio=0)]
        self.screen.set_content(self._marks + self._omarks + self._xmarks + rmarks + self._pmarks,
                                self._labels + self._olabels + self._xlabels + rlabels)

    # ----------------------------------------------------------------- ruler
    def set_ruler(self, a: Optional[tuple], b: Optional[tuple] = None):
        self.ruler = None if a is None or b is None else (tuple(a), tuple(b))
        self._draw_ruler()
        self._update_screen()

    def ruler_length_um(self) -> Optional[float]:
        if self.ruler is None:
            return None
        (a, b) = self.ruler
        return math.hypot(b[0] - a[0], b[1] - a[1])

    def _draw_ruler(self):
        path = QtGui.QPainterPath()
        if self.ruler is not None:
            (a, b) = self.ruler
            path.moveTo(*a)
            path.lineTo(*b)
        self.ruler_item.setPath(path)
        self.ruler_item.setPen(_pen(self.colors["measure"], 1.6))

    # -------------------------------------------------------------- read-out
    def _mouse_moved(self, pos):
        if not self.vb.sceneBoundingRect().contains(pos):
            self.readout.setVisible(False)
            return
        q = self.vb.mapSceneToView(pos)
        self.cursorMoved.emit(q.x(), q.y())
        if not self.opts["cursor"]:
            return
        nd = VD.nd_for(self.pd.span_um) if self.pd else 1
        self.readout.setText(f"x {VD.fmt_num(q.x(), nd)}   y {VD.fmt_num(q.y(), nd)}  µm")
        self.readout.adjustSize()
        self.readout.setVisible(True)
        self.layout_hud()

    # ------------------------------------------------------------------ text
    def _message(self, title: Optional[str], sub: str = ""):
        if not title:
            self.message.setVisible(False)
            return
        pal = self.pal
        self.message.setText(f"{html_esc(title)}<br><span style='font-size:12px; font-weight:400; "
                             f"color:{pal['text_muted'][:7]}'>{html_esc(sub)}</span>" if sub else html_esc(title))
        self.message.setVisible(True)

    def _update_text(self):
        pd = self.pd
        if pd is None:
            self.caption.set_lines([])
            self.legend.set_entries([])
            self._message(None)
            self.layout_hud()
            return
        if pd.n == 0:
            # a plan with no layers (a zero-height mesh): an empty state, never an exception
            self.caption.set_lines([[("No layers", "title"), (" — nothing to print", "body")]])
            self.legend.set_entries([])
            self._message("Nothing to print", "the plan has no layers (a zero-height model has none to slice)")
            self.layout_hud()
            return
        k = pd.clamp(self.k)
        g = pd.layer(k)
        bits = []
        if g.n_arcs:
            bits.append(f"{g.n_drops:,} Arc{'s' if g.n_drops != 1 else ''}")
            if g.n_drops != g.n_arcs:
                bits.append(f"{g.n_arcs:,} pillar centres")
        if g.n_paths:
            bits.append(f"{g.n_paths:,} path{'s' if g.n_paths != 1 else ''}")
        if g.ref:
            bits.append("+ reference set")
        if g.n_dropped:
            bits.append(f"not printed: {g.n_dropped:,} contour{'s' if g.n_dropped != 1 else ''}")
        n_flag = len(self._marks)
        if n_flag:
            bits.append(f"{n_flag:,} flagged spot{'s' if n_flag != 1 else ''} (×)")
        lines = [[(f"Layer {k:,}", "title")] + ([(" · " + " · ".join(bits), "body")] if bits else [])]
        ink = getattr(pd, "ink", None)
        if ink is not None:                         # 1.9 (C2 / C3): which ink prints this layer, the order in words
            rl = ink.run_line(k)
            if rl:
                lines.append([(rl, "accent")])
            ol = ink.order_line()
            if ol:
                lines.append([(ol, "body")])
        exd = self.ex
        if exd and isinstance(exd, dict) and exd.get("ex") is not None:
            ex = exd["ex"]
            n_sp = len(getattr(ex, "spots", None) or [])
            allowed = float(getattr(ex, "allowed_step_um", 0.0) or 0.0)
            xb = []
            if n_sp:
                xb.append(f"{n_sp} overhang spot{'s' if n_sp != 1 else ''} (numbered as in the inspector)")
            if allowed and (n_sp or "SUPPORT" in (getattr(ex, "codes", ()) or ())):
                xb.append(f"reach limit = layer {k - 1:,} + {allowed:.2f} µm (est.)")
            src = str(exd.get("source") or "")
            if src and not src.startswith("SliceResult.explain_layer"):
                xb.append(src)
            if xb:
                lines.append([(" · ".join(xb), "body")])
        elif pd.explain_error(k):
            lines.append([(f"explanation unavailable: {pd.explain_error(k)}", "warn")])
        if self.opts["order"]:
            o = pd.order(k)
            nd = VD.nd_for(pd.span_um)
            lines.append([(f"print order ({o['order']}): {o['n']:,} feature{'s' if o['n'] != 1 else ''} · travel "
                           f"{VD.fmt_um(o['travel_mm'] * 1000.0, nd)} (est.)"
                           + (f" · numbers on the first {MAX_ORDER_LABELS}" if o["n"] > MAX_ORDER_LABELS else ""),
                           "travel")])
        if self.opts["bead"]:
            lw = float(pd.profile.line_width_mm) * 1000.0
            ws = sorted({w for v in g.path_w.values() for w in v}) if pd.profile.width_table() else []
            if not ws or (len(ws) == 1 and ws[0] == lw):
                lines.append([(f"bead width: paths at the {VD.fmt_um(lw, 1)} printed line, pillar Arcs as the "
                               "disc they print", "body")])
            else:                                       # the bead at the stack height under it (width table)
                bw = VD.fmt_um(ws[0], 1) if len(ws) == 1 else f"{VD.fmt_num(ws[0], 1)}–{VD.fmt_um(ws[-1], 1)}"
                lines.append([(f"bead width: paths at {bw} by stack height, pillar Arcs as the disc they print",
                               "body")])
        if self.print_on and self._print_caption:
            lines[0] = list(lines[0]) + [(" · ", "body")] + list(self._print_caption)
        self.caption.set_lines(lines)
        # the empty-layer message
        if not g.has_deposits:
            if g.n_dropped:
                self._message("Nothing printed on this layer",
                              f"everything is narrower than the {pd.profile.min_trace_um:g} µm min trace")
            else:
                self._message(f"No deposits on layer {k:,}", "the plan has no Arc or path here")
        else:
            self._message(None)
        self.legend.set_entries(self._legend_entries(g))
        self.layout_hud()

    def _legend_entries(self, g: VD.LayerGeom) -> list:
        c = self.colors
        pd = self.pd
        k = g.k
        out = []
        ink = getattr(pd, "ink", None)
        if ink is not None:                         # 1.9 (C2 / C3): the inks, this layer's marked
            out += ink.legend(c, k)
        for st, word in (("ok", "✓ ok"), ("warn", "▲ WARN"), ("fail", "✕ FAIL")):
            if g.arcs.get(st) and not (ink is not None and st == "ok"):
                out.append(("ring", c[st], f"pillar Arc {word}"))
        for kind in ("wall", "outline", "fill", "frame"):
            if g.paths.get(kind) and ink is None:
                out.append(("line", c[kind], f"{kind} path"))
        for st, word in (("warn", "▲ WARN"), ("fail", "✕ FAIL")):
            if g.paths.get(st):
                out.append(("thick", c[st], f"path {word} (flagged)"))
        if g.ref:
            out.append(("ring", c["ref_set"], "reference set"))
        if g.left_out:
            out.append(("dash", c["dropped"], "drop left out (growth matching)"))
        if self.opts["below"] and k > 0 and pd.layer(k - 1).lines():
            cb = c["layer_below"]
            if ink is not None:
                cb = VD.mix(self.ink_colors(k - 1)["deposit"], c["layer_below"], 0.4)
            out.append(("dash", cb, f"layer {k - 1:,} (below)"))
        if g.section:
            out.append(("dot", c["section"], "slice section (design)"))
        if self.opts["removed"] and g.dropped:
            out.append(("dash", c["dropped"], "not printed (narrower than the min trace)"))
        if self._marks:
            out.append(("x", c["fail"] if any(m.get("sev") == "fail" for m in self._marks) else c["warn"],
                        "flag on this layer (code)"))
        if self.ex and isinstance(self.ex, dict) and self.ex.get("ex") is not None:
            ex = self.ex["ex"]
            if getattr(ex, "below", None) is not None and not getattr(ex.below, "is_empty", True):
                out.append(("fill", c["layer_below"], f"layer {k - 1:,} cross-section"))
            if pd.reach_limit(k, ex) is not None:
                out.append(("dash", c["ok"], "reach limit (allowed step)"))
            if getattr(ex, "spots", None):
                out.append(("badge", c["fail"], "overhang spot (numbered)"))
        if self.opts["bead"] and (g.paths or g.discs or g.ref):
            out.append(("fill", c["deposit"], "printed width (bead)"))
        if self.opts["order"]:
            out.append(("dash", c["travel"], "travel, visiting order numbered"))
        if self.print_on and self._tl is not None:
            cd = self.ink_colors(k)["deposit"]
            out.append(("thick", cd, "printed bead (at its width)"))
            if any(st.kind == "drop" for st in self._tl.strokes):
                out.append(("fill", cd, "drop (disc)"))
            out.append(("dash", c["travel"], "travel (no ink)"))
            out.append(("ring", self.pal["accent"][:7], "nozzle"))
            if self._pbelow:
                out.append(("fill", c["layer_below"], "layers below (printed)"))
            cv = self._cov
            if cv is not None and cv.available and self._cov_on:
                if cv.gaps:
                    out.append(("fill", c["fail"], "gap — not covered"))
                if cv.spill:
                    out.append(("fill", c["warn"], "spill — outside the design"))
                if cv.overlap:
                    out.append(("fill", c["axis_z"], "printed twice"))
        if pd.cal_box_um():
            out.append(("dash", c["cal_box"], f"calibration box {VD.fmt_um(pd.cal_box_um(), 0)}"))
        return out

    # -------------------------------------------------------------------- HUD
    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if not self._user_view and self.pd is not None:
            QtCore.QTimer.singleShot(0, self._refit_if_auto)
        self.layout_hud()

    def _refit_if_auto(self):
        if not self._user_view:
            self.fit()
            self.layout_hud()

    def _legend_corner(self, r: QtCore.QRect, size: QtCore.QSize, avoid_top: int, avoid_tl: int = 0) -> QtCore.QPoint:
        """The plot corner whose legend box covers the fewest deposit points of the layer (frames' loc='best')."""
        m = 10
        cands = [QtCore.QPoint(r.right() - size.width() - m, max(r.top() + m, avoid_top)),           # top-right
                 QtCore.QPoint(r.left() + m, max(r.top() + m, int(getattr(self, "top_reserved", 0)),
                                                 int(avoid_tl))),                                       # top-left
                 QtCore.QPoint(r.right() - size.width() - m, r.bottom() - size.height() - m - 34),   # bottom-right
                 QtCore.QPoint(r.left() + m, r.bottom() - size.height() - m - 44)]                   # bottom-left
        pd = self.pd
        if pd is None or pd.n == 0:
            return cands[0]
        g = pd.layer(pd.clamp(self.k))
        pts = [a for a in g.lines()] + list(g.section)
        if self.ex and isinstance(self.ex, dict) and self.ex.get("ex") is not None:
            pts += [r_ for poly in shapely_rings(getattr(self.ex["ex"], "below", None)) for r_ in poly]
        # flag labels reach ~80 px right of their ×: count points along them too (in data units)
        vr = self.vb.viewRect()
        um_px = vr.width() / max(1.0, self.vb.width())
        lab = [(m["x"] + dx * um_px, m["y"] - 10 * um_px) for m in self._marks for dx in (0, 20, 45, 70, 95)]
        lab += [(l_["x"] + 8 * um_px, l_["y"]) for l_ in self._olabels[:200]]
        if lab:
            pts.append(np.asarray(lab, dtype=float))
        if not pts:
            return cands[0]
        xy = np.vstack([a[:, :2] for a in pts if len(a)])
        best, best_n = cands[0], None
        for c in cands:
            tl = self.canvas.mapToScene(self.canvas.mapFrom(self, c))
            br = self.canvas.mapToScene(self.canvas.mapFrom(self, c + QtCore.QPoint(size.width(), size.height())))
            a = self.vb.mapSceneToView(tl)
            b = self.vb.mapSceneToView(br)
            x0, x1 = sorted((a.x(), b.x()))
            y0, y1 = sorted((a.y(), b.y()))
            n = int(((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)).sum())
            if best_n is None or n < best_n:
                best, best_n = c, n
            if n == 0:
                break
        return best

    def plot_rect(self) -> QtCore.QRect:
        r = self.vb.sceneBoundingRect()
        tl = self.canvas.mapFromScene(r.topLeft())
        br = self.canvas.mapFromScene(r.bottomRight())
        tl = self.canvas.mapTo(self, tl)
        br = self.canvas.mapTo(self, br)
        return QtCore.QRect(tl, br)

    _in_layout = False

    def layout_hud(self, *args):
        if self._in_layout:
            return
        self._in_layout = True
        try:
            self._layout_hud()
        finally:
            self._in_layout = False
        self.screen.update()

    def _layout_hud(self):
        r = self.plot_rect()
        m = 10
        self.chip.adjustSize()
        self.chip.move(self.width() - self.chip.width() - 12, 12)
        narrow = self.width() < NARROW_PANE_PX
        ex = self.legend.expanded_size()
        self.legend.auto_collapse(narrow or ex.width() * ex.height() > LEGEND_MAX_FRAC * max(1, r.width() * r.height()))
        top = (self.chip.geometry().bottom() + 8) if self.chip.isVisible() else r.top() + m
        top = max(top, int(getattr(self, "top_reserved", 0)))
        if self.covchip.isVisible():                     # the coverage chip: the plot's top-left corner
            self.covchip.adjustSize()
            self.covchip.move(r.left() + m, r.top() + m)
        self.legend.move(self._legend_corner(r, self.legend.size(), top,
                                             self.covchip.geometry().bottom() + 6 if self.covchip.isVisible() else 0))
        from .view3d import CAPTION_DETAIL
        self.caption.set_compact(narrow or not CAPTION_DETAIL["on"])
        self.caption.set_max_width(max(80, r.width() - 2 * m - (self.readout.width() + 12 if self.readout.isVisible()
                                                                 else 0)))
        self.caption.move(r.left() + m, r.bottom() - self.caption.height() - m)
        self.readout.adjustSize()
        self.readout.move(r.right() - self.readout.width() - m, r.bottom() - self.readout.height() - m)
        self.message.setMaximumWidth(max(160, r.width() - 2 * m))
        self.message.setWordWrap(True)
        self.message.adjustSize()
        self.message.move(r.center().x() - self.message.width() // 2, r.center().y() - self.message.height() // 2)
        self.screen.hud = self.hud_rects()

    def hud_rects(self) -> list:
        """The HUD widgets' rects in the plot's viewport coordinates (labels keep clear of them)."""
        out = []
        vp = self.canvas.viewport()
        for w in (self.legend, self.caption, self.readout, self.message, self.chip, self.covchip):
            if w.isVisible():
                g = w.geometry()
                tl = vp.mapFrom(self, g.topLeft())
                out.append(QRectF(tl.x(), tl.y(), g.width(), g.height()))
        return out

    # ------------------------------------------------------------- print (v1.0)
    def set_print_mode(self, on: bool):
        """Print mode: the layer's deposits dim, the printed beads build up behind the nozzle marker (the workspace
        drives the progress), the coverage overlay and its chip on top."""
        self.print_on = bool(on)
        if not on:
            self._tl = None
            self._pbelow = []
            self._cov = None
            self._pmarks = []
            self._print_caption = []
            self._clear(self.pgroup)
            self._pitems = {}
            self.covchip.setVisible(False)
        self.redraw()

    def set_print_timeline(self, tl, below: Sequence = (), caption: Sequence = ()):
        """A layer's timeline (`playback.Timeline`) and the strokes of the layers below (cumulative view)."""
        self._tl = tl
        self._pbelow = list(below or [])
        self._print_caption = list(caption or [])
        self._clear(self.pgroup)
        self._pitems = {}
        self._pdone = 0
        c = self.colors
        # layers below: each one a faint stroke of its beads, so the layers accumulate darker
        for strokes in self._pbelow:
            by_w: dict = {}
            discs = QtGui.QPainterPath()
            for st in strokes:
                if st.kind == "path" and len(st.pts) >= 2:
                    by_w.setdefault(round(st.width_um, 1), []).append(st.pts)
                elif st.kind == "drop" and len(st.pts):
                    r = st.width_um / 2.0
                    discs.addEllipse(QPointF(float(st.pts[0, 0]), float(st.pts[0, 1])), r, r)
            for w, lines in by_w.items():
                self._add(self.pgroup, lines_path(lines), _pen(c["layer_below"], max(w, 0.1), alpha=0.10,
                                                               cosmetic=False), z=4.5)
            if not discs.isEmpty():
                self._add(self.pgroup, discs, None, QtGui.QBrush(_qc(c["layer_below"], 0.10)), z=4.5)
        self._draw_coverage()
        self.set_print_s(0.0, force=True)
        self._update_text()

    def set_print_caption(self, caption: Sequence):
        self._print_caption = list(caption or [])
        self._update_text()

    def _pitem(self, key: str, z: float) -> QtWidgets.QGraphicsPathItem:
        it = self._pitems.get(key)
        if it is None:
            it = QtWidgets.QGraphicsPathItem()
            it.setZValue(z)
            it.setParentItem(self.pgroup)
            self._pitems[key] = it
        return it

    def set_print_s(self, s: float, force: bool = False):
        """The playback position (µm along the layer's timeline): the strokes done are drawn as beads (incrementally),
        the stroke in progress up to the marker, travel dashed, the nozzle marker."""
        tl = self._tl
        if tl is None or not self.print_on:
            return
        s = min(max(float(s), 0.0), tl.total)
        n = tl.done_count(s)
        c = self.ink_colors(self.k)                 # 1.9 (C2): the beads of an ink plan in their ink's colour
        if force or n < self._pdone or s < self._ps:
            self._pdone = 0
            self._pdone_paths: dict = {}
            self._pdone_discs = QtGui.QPainterPath()
            self._pdone_travel = QtGui.QPainterPath()
            for key in [k for k in self._pitems if k.startswith("bead:")] + ["discs", "travel"]:
                if key in self._pitems:
                    self._pitems[key].setPath(QtGui.QPainterPath())
        if n > self._pdone:
            for st in tl.strokes[self._pdone:n]:
                if st.kind == "path" and len(st.pts) >= 2:
                    key = round(st.width_um, 1)
                    path = self._pdone_paths.setdefault(key, QtGui.QPainterPath())
                    path.addPath(lines_path([st.pts]))
                elif st.kind == "drop" and len(st.pts):
                    r = st.width_um / 2.0
                    self._pdone_discs.addEllipse(QPointF(float(st.pts[0, 0]), float(st.pts[0, 1])), r, r)
                elif st.kind == "travel" and len(st.pts) >= 2:
                    self._pdone_travel.addPath(lines_path([st.pts]))
            for w, path in self._pdone_paths.items():
                it = self._pitem(f"bead:{w}", 8.5)
                it.setPen(_pen(c["deposit"], max(w, 0.1), alpha=0.7, cosmetic=False))
                it.setPath(path)
            it = self._pitem("discs", 8.6)
            it.setPen(QtGui.QPen(Qt.PenStyle.NoPen))
            it.setBrush(QtGui.QBrush(_qc(c["deposit"], 0.7)))
            it.setPath(self._pdone_discs)
            it = self._pitem("travel", 12.5)
            it.setPen(_pen(c["travel"], 1.1, alpha=0.85, dash=(4, 3)))
            it.setPath(self._pdone_travel)
            self._pdone = n
        # the stroke in progress
        i, part = tl.partial(s)
        cur = self._pitem("cur", 8.7)
        tcur = self._pitem("tcur", 12.6)
        cur.setPath(QtGui.QPainterPath())
        tcur.setPath(QtGui.QPainterPath())
        if part is not None and len(part) >= 2:
            st = tl.strokes[i]
            if st.kind == "travel":
                tcur.setPen(_pen(c["travel"], 1.1, alpha=0.85, dash=(4, 3)))
                tcur.setPath(lines_path([part]))
            else:
                cur.setPen(_pen(c["deposit"], max(st.width_um, 0.1), alpha=0.7, cosmetic=False))
                cur.setPath(lines_path([part]))
        self._ps = s
        m = tl.marker(s)
        self._pmarks = [dict(x=m[0], y=m[1], kind="nozzle")] if m is not None else []
        self._update_screen()

    def print_s(self) -> float:
        return float(self._ps)

    def set_coverage(self, cv, show: bool = True):
        """The coverage of the layer (`playback.CoverageView`): gaps red, spill amber, printed twice tinted, and the
        chip ("Coverage 96.4 % · largest gap 41 µm" or why there is none)."""
        self._cov = cv
        self._cov_on = bool(show)
        self._draw_coverage()
        self._update_text()

    def _draw_coverage(self):
        for key in ("gaps", "spill", "overlap"):
            it = self._pitems.pop(key, None)
            if it is not None:
                it.setParentItem(None)
                if it.scene() is not None:
                    it.scene().removeItem(it)
        cv = self._cov
        if not self.print_on or cv is None:
            self.covchip.setVisible(False)
            return
        c = self.colors
        if cv.available and self._cov_on:
            for key, rings, col, a, z in (("overlap", cv.overlap, c["axis_z"], 0.18, 9.0),
                                          ("spill", cv.spill, c["warn"], 0.40, 9.1),
                                          ("gaps", cv.gaps, c["fail"], 0.55, 9.2)):
                if rings:
                    it = self._add(self.pgroup, polys_path(rings), _pen(col, 0.8, alpha=0.9),
                                   QtGui.QBrush(_qc(col, a)), z=z)
                    if it is not None:
                        self._pitems[key] = it
        self.covchip.setText(cv.chip())
        self.covchip.setProperty("status", cv.status())
        self.covchip.style().unpolish(self.covchip)
        self.covchip.style().polish(self.covchip)
        self.covchip.setToolTip("What this layer deposits against what it should cover (preview.coverage: beads at "
                                "the printed width, drops as discs, est.). Gaps red, spill amber, printed twice tinted."
                                if cv.available else "The coverage model (preview.coverage) is not in this build — "
                                "the playback shows the print order and the beads only.")
        self.covchip.setVisible(True)
        self.layout_hud()

    def set_top_margin(self, px: int):
        """Room above the plot for the floating toolbar (the plot area starts below it)."""
        self.plot.layout.setContentsMargins(4, int(px), 14, 4)
        self.layout_hud()


__all__ = ["LayerView", "ScreenLayer", "lines_path", "polys_path", "shapely_rings"]
