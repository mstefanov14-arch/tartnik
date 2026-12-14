"""
ajslice.gui.echem_page — the Echem tab (v1.3, item 4): how the electrolyte reaches the bottom of the design on screen.

Shown by the workspace in its "echem" mode while *Settings › Ink (electrode metrics) › Show Echem tab* is on.  Four
cards, all on the current design (a lattice, a generated shape, a sliced STL or an optimizer design):

* **Diffusion map** — a vertical cut (X or Y, position slider): the steady-state concentration from the separator side
  (top, c = 1) to the current collector (bottom, c = 0) in a perceptual colour map, flow lines along the flux (dense =
  high flux), printed walls muted, dead-end pores striped; τ, ε, D_eff / D0 and the dead-end share for the cut
  (`echem.diffusion`, in a worker thread).
* **Unit cell** — lattices: one periodic cell solved in 3D (`echem.unitcell`) with its struts and the concentration on
  the mid-plane (OpenGL; a 2D slice picture without it), checked against the TauFactor table.
* **Math** — the equations with this design's numbers (`echem.mathpanel`).
* **Battery check** — the PyBaMM half-cell (`BatteryPanel`, moved here from the lattice card) and the animated
  c_e(z, t) / local state of charge through the thickness (`ProfileView`).

Nothing is written to disk.  Every number is a model or geometry result (est.); the explanations live in tooltips.

1.4 (item 3): `set_pending(text)` — the lattice card's *Battery check* asked for a lattice that is still being
generated: the tab says so with a progress bar and the battery check waits (Run is greyed) until the lattice arrives
(`set_design`); a design without a 3D cell says why in one line (`no_cell_text`); with no design the battery card says
what to do first.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QTimer, Signal

from ..echem import design as ED
from ..echem import diffusion as EDF
from ..echem import mathpanel as EM
from ..echem import unitcell as EU
from . import tokens as T
from .battery_panel import BatteryPanel, ProfileView
from .tasks import Background
from .widgets import Card, MetricTile, NumberField, SegmentedControl, clear_layout, label

log = logging.getLogger(__name__)

CMAP = "cividis"                 # perceptual, colour-blind safe, reads on light and dark surfaces
WALL_MIX = 0.5                   # printed walls: their concentration colour mixed this far toward grey
WALL_GREY = (128, 132, 140)
DEBOUNCE_MS = 150
NO_CELL = "No unit cell for this design"   # v1.3 fix round (2026-11-07): the card's one line (why: its tooltip)
#: 1.4 (item 3): the battery card with no design — the step that comes first
NEEDS_DESIGN = "Needs a design: generate a lattice or slice a model."
#: 1.4 (item 3): while the card's lattice is being generated
PENDING_MAP = "Generating the lattice — its map follows."
PENDING_BATTERY = "Waiting for the lattice."
_TABLE_CELLS_TIP = ("The 3D cell is solved for the computed table's cells: node and diamond trusses and X cells. "
                    "The diffusion map and the battery check work for every design.")


def no_cell_text(design: Any, info: Optional[dict] = None) -> tuple[str, str]:
    """(one line, tooltip) of the unit-cell card for a design with no 3D cell — what it is and why (1.4, item 3)."""
    li = getattr(design, "lattice_info", None) if design is not None else None
    kind = (info or {}).get("kind")
    if isinstance(li, dict) and li:
        lk, cell = li.get("kind"), li.get("cell")
        if lk == "pillar_strut" and cell != "x":
            return "No 3D cell for struts on pillars", ("Pillars with node or pyramid struts are not in the computed "
                                                        "table. " + _TABLE_CELLS_TIP)
        if lk == "truss" and cell == "octet":
            return "No 3D cell for octet cells", "Octet cells are not in the computed table. " + _TABLE_CELLS_TIP
        if lk == "cellular":
            return "Walls: straight channels, no cell", ("Vertical walls leave straight channels (tortuosity 1); the "
                                                         "diffusion map shows them.")
    if kind in ("wavy", "pillars"):
        return "Straight channels, no cell", ("Vertical walls or pillars leave straight channels (tortuosity 1); the "
                                              "diffusion map shows them.")
    if design is None:
        return NO_CELL, "Generate a lattice to see one of its cells solved in 3D."
    return NO_CELL, ("An STL design, a pad or a shape has no repeating cell; the diffusion map covers it. "
                     + _TABLE_CELLS_TIP)


# --------------------------------------------------------------------------- #
# work done in the worker thread (Qt-free)
# --------------------------------------------------------------------------- #
def prepare(design: Any, profile: Any, eps_wall: float) -> dict:
    layers = EDF.design_layers(design, profile)
    info = ED.describe(design, profile, eps_wall=eps_wall, layers=layers)
    return {"layers": layers, "info": info}


def compute_cut(design: Any, profile: Any, layers: dict, axis: str, frac: float, eps_wall: float) -> dict:
    return EDF.diffusion_map(design, profile, axis=axis, frac=frac, eps_wall=eps_wall, layers=layers)


def compute_cell(spec: dict, eps_wall: float) -> dict:
    n = ED.unit_cell_n(spec["cell"], spec["rho"], spec["angle_deg"])
    res = EU.unit_cell(spec["cell"], spec["rho"], spec["angle_deg"], n=n, eps_wall=eps_wall)
    res["mesh"] = EU.surface_mesh(res)
    res.pop("distance", None)
    res.pop("c_walls", None)
    return res


def colour_lut(name: str = CMAP) -> np.ndarray:
    """(256, 4) uint8 of the colour map."""
    cm = pg.colormap.get(name)
    return np.asarray(cm.getLookupTable(0.0, 1.0, 256, alpha=True), dtype=np.uint8)


def cut_rgba(res: dict, lut: Optional[np.ndarray] = None) -> np.ndarray:
    """The map as RGBA [u, z] (pyqtgraph's x-major order; z = 0 the collector): concentration in the colour map,
    walls mixed toward grey, dead-end pores striped darker, isolated pores grey, outside the footprint transparent."""
    lut = colour_lut() if lut is None else lut
    c = np.asarray(res["c"], dtype=float)
    phase = np.asarray(res["phase"])
    idx = np.clip(np.nan_to_num(c, nan=0.0) * 255.0, 0, 255).astype(np.int32)
    rgba = lut[idx].astype(np.float32)
    wall = phase == EDF.WALL
    rgba[wall, :3] = rgba[wall, :3] * (1.0 - WALL_MIX) + np.array(WALL_GREY, np.float32) * WALL_MIX
    iso = (phase != EDF.EMPTY) & ~np.isfinite(c)
    rgba[iso, :3] = np.array(WALL_GREY, np.float32) * 0.6
    dead = np.asarray(res.get("dead", np.zeros_like(wall)), dtype=bool)
    ii, jj = np.indices(phase.shape)
    stripe = dead & (((ii + jj) % 6) < 2)
    rgba[stripe, :3] *= 0.35
    rgba[phase == EDF.EMPTY, 3] = 0
    return np.ascontiguousarray(rgba.astype(np.uint8).transpose(1, 0, 2))


def _rich(text: str) -> QtWidgets.QLabel:
    lb = label(text, None, rich=True)
    lb.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lb


def _gradient_pixmap(lut: np.ndarray, w: int = 120, h: int = 10) -> QtGui.QPixmap:
    img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGBA8888)
    for x in range(w):
        r, g, b, a = (int(v) for v in lut[int(x / max(1, w - 1) * 255)])
        col = QtGui.QColor(r, g, b, a)
        for y in range(h):
            img.setPixelColor(x, y, col)
    return QtGui.QPixmap.fromImage(img)


def _swatch(rgb, w: int = 14, h: int = 10, stripes: bool = False) -> QtGui.QPixmap:
    pm = QtGui.QPixmap(w, h)
    pm.fill(QtGui.QColor(*rgb))
    if stripes:
        p = QtGui.QPainter(pm)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 160), 2))
        for x in range(-h, w, 5):
            p.drawLine(x, h, x + h, 0)
        p.end()
    return pm


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #
class EchemPage(QtWidgets.QWidget):
    """The Echem tab (see the module docstring).  `set_design(design, profile)` with what the workspace shows;
    `set_battery_design(design_dict, profile)` from the lattice card's *Battery check*."""

    computed = Signal(str)                 # "prep" | "cut" | "cell" when a result is on screen (tests, the shell)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None, *, gl: Optional[bool] = None,
                 theme: str = T.DEFAULT_THEME) -> None:
        super().__init__(parent)
        self.setObjectName("echemPage")
        self.theme = theme
        self.design: Any = None
        self.profile: Any = None
        self.layers: Optional[dict] = None
        self.info: Optional[dict] = None
        self.cut: Optional[dict] = None
        self.cell: Optional[dict] = None
        self._battery_override: Optional[tuple] = None
        self._pending: Optional[str] = None             # 1.4 (item 3): a lattice being generated for this tab
        self._dirty = False
        self._gl_req = gl
        self._gl = None
        self._lut = colour_lut()
        self.bg = Background(self, max_workers=2)
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)            # a running cell solve never holds up the exit
        self._cut_timer = QTimer(self)
        self._cut_timer.setSingleShot(True)
        self._cut_timer.setInterval(DEBOUNCE_MS)
        self._cut_timer.timeout.connect(self._start_cut)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QtWidgets.QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        outer.addWidget(self.scroll)
        body = QtWidgets.QWidget()
        body.setObjectName("echemBody")
        self.scroll.setWidget(body)
        v = QtWidgets.QVBoxLayout(body)
        v.setContentsMargins(16, 12, 16, 16)
        v.setSpacing(12)

        # header
        head = QtWidgets.QHBoxLayout()
        self.title = label("Echem", "title")
        self.subtitle = label("", "caption")
        head.addWidget(self.title)
        head.addSpacing(10)
        head.addWidget(self.subtitle, 1)
        head.addWidget(label("Wall porosity", "muted"))
        self.eps_wall = NumberField(minimum=0.0, maximum=0.9, step=0.01, decimals=2, value=0.27)
        self.eps_wall.setFixedWidth(84)
        self.eps_wall.setToolTip("Porosity inside a printed line, ε_wall (FIB-SEM of the 120 µm wavy wall: 0.27 ± "
                                 "0.04, range 0.16–0.34). The walls carry electrolyte at D0 · ε_wall^1.5.")
        self.eps_wall.valueEdited.connect(lambda _v: self._eps_changed())
        head.addWidget(self.eps_wall)
        v.addLayout(head)
        self.busy_bar = QtWidgets.QProgressBar()             # 1.4 (item 3): the lattice is being generated
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(4)
        self.busy_bar.setToolTip("Generating the lattice in the background (Cancel stops it).")
        self.busy_bar.hide()
        v.addWidget(self.busy_bar)

        # row 1: the map + the unit cell
        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(12)
        self.map_card = self._build_map_card()
        self.cell_card = self._build_cell_card()
        row1.addWidget(self.map_card, 3)
        row1.addWidget(self.cell_card, 2)
        v.addLayout(row1)

        # row 2: the math
        self.math_card = Card("Math")
        self.math_card.title.setToolTip("The equations behind the numbers, with this design's values (est.).")
        self.math_grid = QtWidgets.QGridLayout()
        self.math_grid.setHorizontalSpacing(14)
        self.math_grid.setVerticalSpacing(5)
        self.math_grid.setColumnStretch(1, 1)
        self.math_card.body.addLayout(self.math_grid)
        v.addWidget(self.math_card)

        # row 3: the battery check
        self.battery_card = Card("Battery check")
        self.battery_card.title.setToolTip("An LFP half-cell model of this design (PyBaMM, in its own process). "
                                           "Model, not calibrated to your ink.")
        br = QtWidgets.QHBoxLayout()
        br.setSpacing(16)
        self.battery = BatteryPanel()
        self.profile_view = ProfileView()
        self.battery.resultReady.connect(self.profile_view.set_result)
        br.addWidget(self.battery, 1)
        pv = QtWidgets.QVBoxLayout()
        pv.addWidget(label("Through the thickness", "label"))
        pv.addWidget(self.profile_view)
        pv.addStretch(1)
        br.addLayout(pv, 1)
        self.battery_card.body.addLayout(br)
        v.addWidget(self.battery_card)
        v.addStretch(1)
        self.set_theme(theme)
        self._show_empty()

    # ------------------------------------------------------------------ cards
    def _build_map_card(self) -> Card:
        card = Card("Diffusion map")
        card.title.setToolTip("Steady-state diffusion on a vertical cut: c = 1 at the separator side (top), c = 0 at "
                              "the current collector (bottom), no flux through the sides.")
        ctl = QtWidgets.QHBoxLayout()
        ctl.addWidget(label("Cut", "muted"))
        self.axis = SegmentedControl([("x", "X", None, "A cut along x (the plane y = const)"),
                                      ("y", "Y", None, "A cut along y (the plane x = const)")], current="x")
        self.axis.changed.connect(lambda _k: self._cut_timer.start())
        ctl.addWidget(self.axis)
        self.pos = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.pos.setRange(0, 200)
        self.pos.setValue(100)
        self.pos.setToolTip("Where the cut crosses the footprint")
        self.pos.valueChanged.connect(lambda _v: (self._pos_text(), self._cut_timer.start()))
        ctl.addWidget(self.pos, 1)
        self.pos_lbl = label("", "value")
        self.pos_lbl.setMinimumWidth(90)
        ctl.addWidget(self.pos_lbl)
        card.body.addLayout(ctl)
        self.map_stack = QtWidgets.QStackedWidget()
        self.map_plot = pg.PlotWidget()
        self.map_plot.setMinimumHeight(300)
        self.map_plot.setLabel("left", "z (µm)")
        self.map_plot.getAxis("left").enableAutoSIPrefix(False)
        self.map_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.map_plot.hideButtons()
        self.map_img = pg.ImageItem()
        self.map_plot.addItem(self.map_img)
        self._line_items: list = []
        self.map_plot.scene().sigMouseMoved.connect(self._map_hover)
        self.map_stack.addWidget(self.map_plot)
        self.map_msg = label("Generate a structure or slice a model to see its diffusion map.", "muted")
        self.map_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.map_stack.addWidget(self.map_msg)
        card.body.addWidget(self.map_stack, 1)
        leg = QtWidgets.QHBoxLayout()
        leg.setSpacing(6)
        self.leg_grad = QtWidgets.QLabel()
        self.leg_grad.setPixmap(_gradient_pixmap(self._lut))
        self.leg_grad.setToolTip("Concentration c / c_separator: 0 at the collector, 1 at the separator side.")
        leg.addWidget(label("c  0", "caption"))
        leg.addWidget(self.leg_grad)
        leg.addWidget(label("1", "caption"))
        leg.addSpacing(12)
        for text, pm, tip in (("Printed wall", _swatch(WALL_GREY), "Printed lines: electrolyte only in their pores "
                                                                   "(D0 · ε_wall^1.5); colour muted."),
                              ("Dead-end", _swatch((90, 90, 90), stripes=True), "Channel pores whose flux is below "
                                                                                "1 % of the mean: the electrolyte "
                                                                                "stands still there."),
                              ("Flow lines", None, "Each line carries the same share of the flux: dense lines = high "
                                                   "flux.")):
            sw = QtWidgets.QLabel()
            if pm is not None:
                sw.setPixmap(pm)
            else:
                sw.setText("—")
            sw.setToolTip(tip)
            tl = label(text, "caption")
            tl.setToolTip(tip)
            leg.addWidget(sw)
            leg.addWidget(tl)
        leg.addStretch(1)
        card.body.addLayout(leg)
        tiles = QtWidgets.QHBoxLayout()
        self.t_tau = MetricTile("Tortuosity", "—")
        self.t_eps = MetricTile("Porosity", "—")
        self.t_deff = MetricTile("Transport", "—")
        self.t_dead = MetricTile("Dead-end pores", "—")
        for t, tip in ((self.t_tau, "τ = ε D0 / D_eff (TauFactor's tortuosity factor)"),
                       (self.t_eps, "ε: the electrolyte's share of the cut (channels + ε_wall × walls)"),
                       (self.t_deff, "D_eff / D0 through the thickness on this cut"),
                       (self.t_dead, "Channel pores with flux below 1 % of the mean")):
            t.setToolTip(tip)
            tiles.addWidget(t)
        card.body.addLayout(tiles)
        self.map_status = label("", "caption")
        self.hover = label("", "caption")
        card.body.addWidget(self.hover)
        card.body.addWidget(self.map_status)
        return card

    def _build_cell_card(self) -> Card:
        card = Card("Unit cell")
        card.title.setToolTip("One periodic cell of the lattice solved in 3D (channels only, periodic sides), the "
                              "check against the TauFactor table.")
        self.cell_view_seg = SegmentedControl([("3d", "3D", None, "The struts and the mid-plane in 3D"),
                                               ("slice", "Slice", None, "The mid-plane x–z")], current="3d")
        self.cell_view_seg.changed.connect(self._cell_view_picked)
        card.add_head_widget(self.cell_view_seg)
        self.cell_stack = QtWidgets.QStackedWidget()
        self.cell_slice = pg.PlotWidget()
        self.cell_slice.setMinimumHeight(260)
        self.cell_slice.setAspectLocked(True)
        self.cell_slice.hideButtons()
        self.cell_slice.setLabel("bottom", "x (voxels)")
        self.cell_slice.setLabel("left", "z (voxels)")
        self.cell_img = pg.ImageItem()
        self.cell_slice.addItem(self.cell_img)
        self.cell_stack.addWidget(self.cell_slice)              # 0: the slice (always there)
        self.cell_msg = label(NO_CELL, "muted")                 # v1.3 fix round (2026-11-07): short; why: its tip
        self.cell_msg.setToolTip("A unit cell is solved for node, diamond and x lattices.")
        self.cell_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cell_msg.setWordWrap(True)
        self.cell_stack.addWidget(self.cell_msg)                # 1: no cell
        self.cell_gl = None                                     # 2: the 3D view, made on first use when GL works
        card.body.addWidget(self.cell_stack, 1)
        self.cell_tiles = QtWidgets.QWidget()
        tiles = QtWidgets.QHBoxLayout(self.cell_tiles)
        tiles.setContentsMargins(0, 0, 0, 0)
        self.c_tau = MetricTile("3D cell", "—")
        self.c_tab = MetricTile("Table", "—")
        self.c_dev = MetricTile("Difference", "—")
        for t in (self.c_tau, self.c_tab, self.c_dev):
            tiles.addWidget(t)
        card.body.addWidget(self.cell_tiles)
        self.cell_status = label("", "caption")
        card.body.addWidget(self.cell_status)
        return card

    # ------------------------------------------------------------------ GL
    def gl_ok(self) -> bool:
        if self._gl is None:
            if self._gl_req is not None:
                self._gl = bool(self._gl_req)
            else:
                try:
                    from .view3d import gl_status
                    self._gl = bool(gl_status().ok)
                except Exception:                                # noqa: BLE001
                    self._gl = False
        return bool(self._gl)

    def _ensure_gl(self):
        if self.cell_gl is not None or not self.gl_ok():
            return self.cell_gl
        try:
            import pyqtgraph.opengl as gl
            w = gl.GLViewWidget()
            w.setMinimumHeight(260)
            w.setCameraPosition(distance=200, elevation=18, azimuth=-60)
            self.cell_gl = w
            self.cell_stack.addWidget(w)
        except Exception as exc:                                 # noqa: BLE001 - a broken GL stack: the slice stays
            log.debug("echem 3D view: %s", exc)
            self._gl = False
            self.cell_gl = None
        return self.cell_gl

    # ------------------------------------------------------------------ API
    def set_theme(self, theme: str) -> None:
        self.theme = theme
        p = T.palette(theme)
        for w in (self.map_plot, self.cell_slice):
            w.setBackground(p["surface_1"])
            for ax in ("left", "bottom"):
                a = w.getAxis(ax)
                a.setPen(p["text_muted"])
                a.setTextPen(p["text_muted"])
        self.battery.retheme(theme)
        self.profile_view.retheme(theme)
        if self.cell_gl is not None:
            self.cell_gl.setBackgroundColor(p["surface_1"][:7])
        self.setStyleSheet(f"#echemPage, #echemBody {{ background: {p['bg_app'][:7]}; }}")

    def retheme(self, theme: str) -> None:                          # the window's re-theme walk
        self.set_theme(theme)

    def set_design(self, design: Any, profile: Any = None) -> None:
        """The design on screen (None = nothing): recomputed when the tab is visible (or `refresh()`)."""
        arrived = self._pending is not None and design is not None
        if arrived:
            self._end_pending()                                # 1.4 (item 3): the awaited lattice arrived
        if design is self.design and (profile is None or profile is self.profile):
            if arrived:
                self._restore()
            return
        self.design = design
        self.profile = profile if profile is not None else getattr(design, "profile", None)
        self._battery_override = None
        self.layers = self.info = self.cut = self.cell = None
        for s in ("prep", "cut", "cell"):
            self.bg.supersede(s)
        if design is None:
            self._show_empty()
            self._battery_from_info()
            return
        self._dirty = True
        if self.isVisible() or arrived:                       # 1.4 (item 3): asked for, so computed at once
            self.refresh()

    def set_battery_design(self, design: Optional[dict], profile: Any = None) -> None:
        """The lattice card's design (`battery.tiers` format) for the battery check, until another design comes."""
        self._battery_override = (design, profile) if design else None
        self._battery_from_info()

    # ------------------------------------------------------------------ 1.4 (item 3): a lattice on its way
    def pending(self) -> bool:
        return self._pending is not None

    def set_pending(self, text: Optional[str] = PENDING_MAP) -> None:
        """The lattice card asked for a lattice that is still being generated: the map says so (with a progress bar),
        the unit cell and the battery check wait (Run greyed) until `set_design` brings it.  None: it will not come
        (cancelled or refused) — the tab shows what it showed before."""
        if text is None:
            if self._pending is not None:
                self._end_pending()
                self._restore()
            return
        self._pending = str(text)
        self._battery_override = None
        self.busy_bar.show()
        self.map_msg.setText(self._pending)
        self.map_stack.setCurrentIndex(1)
        self.subtitle.setText("")
        self.cell_msg.setText("The unit cell follows the lattice.")
        self.cell_msg.setToolTip(_TABLE_CELLS_TIP)
        self.cell_stack.setCurrentIndex(1)
        self.cell_tiles.setVisible(False)
        self.cell_view_seg.setVisible(False)
        self.battery.set_tiers([], self.profile)
        self.battery.status.setText(PENDING_BATTERY)

    def _end_pending(self) -> None:
        self._pending = None
        self.busy_bar.hide()

    def _restore(self) -> None:
        """Back to the current design's state after a pending lattice that did not come."""
        if self.design is None:
            self._show_empty()
            self._battery_from_info()
            return
        if self.cut is not None:
            self.map_stack.setCurrentIndex(0)
            self._draw_map()
        else:
            self._dirty = True
            if self.isVisible():
                self.refresh()
        if self.cell is not None:
            self._on_cell(self.cell)
        elif self.info is not None:
            self._show_no_cell()
        self._battery_from_info()

    def refresh(self) -> None:
        """Compute everything for the current design (in the worker)."""
        self._dirty = False
        if self.design is None:
            return
        self.map_status.setText("Reading the design…")
        self.bg.submit("prep", prepare, self.design, self.profile, self._eps(), on_done=self._on_prep,
                       on_error=lambda e: self._failed("map", e))

    def wait_idle(self, timeout_s: float = 60.0) -> bool:
        if self._cut_timer.isActive():
            self._cut_timer.stop()
            self._start_cut()
        return self.bg.wait_idle(timeout_s)

    def set_cut(self, axis: str = "x", frac: float = 0.5) -> None:
        """Move the cut (tests, the shell); recomputed at once."""
        self.axis.set_current(axis)
        self.pos.blockSignals(True)
        self.pos.setValue(int(round(float(frac) * self.pos.maximum())))
        self.pos.blockSignals(False)
        self._pos_text()
        self._start_cut()

    def state(self) -> dict:
        """What is on screen (tests): kind, cut numbers, cell numbers, math rows, battery readiness."""
        return {"kind": (self.info or {}).get("kind"), "label": (self.info or {}).get("label"),
                "tau": (self.cut or {}).get("tau"), "eps": (self.cut or {}).get("eps"),
                "deff_ratio": (self.cut or {}).get("deff_ratio"), "lines": len((self.cut or {}).get("lines") or []),
                "cell_tau": (self.cell or {}).get("tau"), "cell_dev": (self.cell or {}).get("dev_tau"),
                "math": [r["key"] for r in self._math_rows], "battery_ready": self.battery.btn.isEnabled(),
                "map_shown": self.map_stack.currentIndex() == 0}

    _math_rows: list = []

    # ------------------------------------------------------------------ events
    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        if self._dirty:
            self.refresh()

    def _eps(self) -> float:
        v = self.eps_wall.value()
        return float(v) if v is not None else 0.27

    def _eps_changed(self) -> None:
        if not self.eps_wall.isValid():
            return
        self.battery._overrides["eps_wall"] = self._eps()
        self.battery._fill_params()
        if self.design is not None:
            self.refresh()
        else:
            self._battery_from_info()

    def _pos_text(self) -> None:
        if not self.layers or self.layers.get("footprint") is None:
            self.pos_lbl.setText("")
            return
        frac = self.pos.value() / self.pos.maximum()
        try:
            pos = EDF.cut_position(self.layers, self.axis.current(), frac)
        except Exception:                                        # noqa: BLE001
            self.pos_lbl.setText("")
            return
        other = "y" if self.axis.current() == "x" else "x"
        self.pos_lbl.setText(f"{other} = {pos * 1000:,.0f} µm")

    # ------------------------------------------------------------------ results
    def _failed(self, what: str, exc: BaseException) -> None:
        log.debug("echem %s failed", what, exc_info=exc)
        text = f"The {what} could not be computed: {exc}"[:100]
        (self.map_status if what != "cell" else self.cell_status).setText(text)

    def _on_prep(self, res: dict) -> None:
        self.layers, self.info = res["layers"], res["info"]
        self.subtitle.setText(f"{self.info['label']} · {self.info['height_um']:,.0f} µm tall"
                              + (f" · ρ̄ {self.info['density']:.3f}" if self.info.get("density") else ""))
        self.subtitle.setToolTip(f"Sections from: {self.layers.get('source', '')}. The cut uses the design's "
                                 "sections; the printed beads may be wider.")
        if self.layers.get("footprint") is None:
            self._show_empty("Nothing is printed in this design.")
            return
        self.map_stack.setCurrentIndex(0)
        self._pos_text()
        self._fill_math()
        self._battery_from_info()
        self._start_cut()
        spec = self.info.get("unit_cell")
        if spec:
            self.cell_status.setText("Solving one cell in 3D…")
            self.bg.submit("cell", compute_cell, spec, self._eps(), on_done=self._on_cell,
                           on_error=lambda e: self._failed("cell", e))
        else:
            self._show_no_cell()
        self.computed.emit("prep")

    def _start_cut(self) -> None:
        if self.design is None or self.layers is None:
            return
        frac = self.pos.value() / self.pos.maximum()
        self.map_status.setText("Solving the cut…")
        self.bg.submit("cut", compute_cut, self.design, self.profile, self.layers, self.axis.current(), frac,
                       self._eps(), on_done=self._on_cut, on_error=lambda e: self._failed("map", e))

    def _on_cut(self, res: dict) -> None:
        self.cut = res
        self._draw_map()
        ch = res.get("channels") or {}
        self.t_tau.set("Tortuosity", f"{res['tau']:.3f}" if math.isfinite(res["tau"]) else "∞",
                       "τ = ε D0 / D_eff on this cut (TauFactor's tortuosity factor; walls conduct). Channels only: "
                       f"{ch.get('tau', float('nan')):.3f}.")
        self.t_eps.set("Porosity", f"{res['eps']:.3f}",
                       f"Electrolyte share of the cut: channels {res['eps_channel']:.3f} + ε_wall × walls.")
        self.t_deff.set("Transport", f"{res['deff_ratio']:.3f}",
                        "D_eff / D0 = total flux × thickness / (width × D0 × Δc) on this cut.")
        self.t_dead.set("Dead-end pores", f"{res['dead_share'] * 100:.1f} %",
                        "Share of the channel pores with flux below 1 % of the mean flux, or no path to a face.",
                        status="warn" if res["dead_share"] > 0.05 else None)
        coarse = " · coarse pixels" if res.get("coarse") else ""
        rows = f" · {res['rows_per_px']} layers per row" if res.get("rows_per_px", 1) > 1 else ""
        self.map_status.setText(f"{res['phase'].shape[1]} × {res['phase'].shape[0]} pixels of {res['du_um']:.1f} × "
                                f"{res['dz_um']:.1f} µm{rows}{coarse} · {res['seconds']:.1f} s")
        self._fill_math()
        if self._battery_source() == "cut":
            self._battery_from_info()
        self.computed.emit("cut")

    def _on_cell(self, res: dict) -> None:
        self.cell = res
        self.cell_tiles.setVisible(True)
        self._draw_cell()
        dev = res.get("dev_tau")
        tab = (res.get("table") or {}).get("tau")
        flags = (res.get("table") or {}).get("flags") or []
        self.c_tau.set("3D cell", f"{res['tau']:.3f}",
                       f"Channels only, periodic sides; D_eff / D0 {res['deff_ratio']:.3f}, ε {res['eps']:.3f}. With "
                       f"the walls' pores: τ {res['walls']['tau']:.3f}, D_eff / D0 {res['walls']['deff_ratio']:.3f}."
                       if res.get("walls") else "Channels only, periodic sides.")
        self.c_tab.set("Table", f"{tab:.3f}" if tab else "—",
                       "TauFactor table (voxelized cell), interpolated in density and angle. " + " ".join(flags))
        self.c_dev.set("Difference", (f"{dev * 100:+.1f} %" if dev is not None else "—"),
                       "3D cell vs the table; the check passes within 5 %.",
                       status=None if dev is None or abs(dev) <= 0.05 else "warn")
        self.cell_status.setText(f"{res['cell']} · ρ̄ {res['rho_real']:.3f} · {res['angle_real']:.1f}° · "
                                 f"{res['n']} × {res['n']} × {res['nh']} voxels · {res['seconds']:.1f} s"
                                 + (" · outside the table" if flags else ""))
        self._fill_math()
        self.computed.emit("cell")

    # ------------------------------------------------------------------ drawing
    def _show_empty(self, text: Optional[str] = None) -> None:
        self.map_msg.setText(text or "Generate a structure or slice a model to see its diffusion map.")
        self.map_stack.setCurrentIndex(1)
        self.subtitle.setText("")
        for t, n in ((self.t_tau, "Tortuosity"), (self.t_eps, "Porosity"), (self.t_deff, "Transport"),
                     (self.t_dead, "Dead-end pores")):
            t.set(n, "—")
        self.map_status.setText("")
        self.hover.setText("")
        self.pos_lbl.setText("")
        self._show_no_cell()
        self._fill_math()

    def _show_no_cell(self) -> None:
        """v1.3 fix round (2026-11-07): no cell — the card's one short line ("No unit cell for this design", the
        message page); why is its tooltip.  1.4 (item 3): the line names the design's own reason (`no_cell_text`)."""
        line, tip = no_cell_text(self.design, self.info)
        self.cell_msg.setText(line)
        self.cell_msg.setToolTip(tip)
        self.cell_stack.setCurrentIndex(1)
        self.cell_tiles.setVisible(False)
        self.cell_view_seg.setVisible(False)
        for t, n in ((self.c_tau, "3D cell"), (self.c_tab, "Table"), (self.c_dev, "Difference")):
            t.set(n, "—")
        self.cell_status.setText("")

    def _draw_map(self) -> None:
        res = self.cut
        if res is None:
            return
        p = T.palette(self.theme)
        rgba = cut_rgba(res, self._lut)
        self.map_img.setImage(rgba, autoLevels=False)
        W = res["phase"].shape[1] * res["du_um"]
        H = res["phase"].shape[0] * res["dz_um"]
        self.map_img.setRect(QtCore.QRectF(res["u_left_um"], 0.0, W, H))
        for it in self._line_items:
            self.map_plot.removeItem(it)
        self._line_items = []
        halo = pg.mkPen((0, 0, 0, 110), width=3)
        pen = pg.mkPen((255, 255, 255, 220), width=1.5)
        for ln in res.get("lines") or []:
            for pn in (halo, pen):
                it = pg.PlotCurveItem(ln[:, 0], ln[:, 1], pen=pn)
                self.map_plot.addItem(it)
                self._line_items.append(it)
        self.map_plot.setLabel("bottom", f"{res['axis']} (µm)")
        self.map_plot.setXRange(res["u_left_um"], res["u_left_um"] + W, padding=0.01)
        self.map_plot.setYRange(0.0, H, padding=0.02)
        self.map_plot.setBackground(p["surface_1"])

    def _map_hover(self, pos) -> None:
        res = self.cut
        if res is None:
            return
        vb = self.map_plot.getPlotItem().vb
        if not self.map_plot.sceneBoundingRect().contains(pos):
            return
        pt = vb.mapSceneToView(pos)
        u, z = pt.x(), pt.y()
        j = int((u - res["u_left_um"]) / res["du_um"])
        i = int(z / res["dz_um"])
        nz, nu = res["phase"].shape
        if not (0 <= i < nz and 0 <= j < nu):
            self.hover.setText("")
            return
        ph = int(res["phase"][i, j])
        c = res["c"][i, j]
        what = EDF.PHASE_NAMES.get(ph, "")
        if ph == EDF.CHANNEL and bool(res["dead"][i, j]):
            what = "dead-end pore"
        val = f" · c {c:.3f} · flux {res['jmag_rel'][i, j]:.2f} × mean" if np.isfinite(c) else ""
        self.hover.setText(f"{res['axis']} {u:,.0f} µm · z {z:,.1f} µm · {what}{val}")

    def _cell_view_picked(self, key: str) -> None:
        if key == "3d" and self._ensure_gl() is not None:
            self.cell_stack.setCurrentWidget(self.cell_gl)
        else:
            self.cell_stack.setCurrentIndex(0)

    def _draw_cell(self) -> None:
        res = self.cell
        if res is None:
            return
        sl = EU.mid_slice(res)                                   # [z, x]
        cut = {"c": sl, "phase": np.where(np.isfinite(sl), EDF.CHANNEL, EDF.WALL), "dead": np.zeros(sl.shape, bool)}
        rgba = cut_rgba(cut, self._lut)
        self.cell_img.setImage(rgba, autoLevels=False)
        self.cell_img.setRect(QtCore.QRectF(0, 0, sl.shape[1], sl.shape[0]))
        has_gl = self._ensure_gl() is not None
        self.cell_view_seg.setVisible(has_gl)
        if has_gl:
            self._draw_cell_gl()
            if self.cell_view_seg.current() == "3d":
                self.cell_stack.setCurrentWidget(self.cell_gl)
            else:
                self.cell_stack.setCurrentIndex(0)
        else:
            self.cell_stack.setCurrentIndex(0)

    def _draw_cell_gl(self) -> None:
        import pyqtgraph.opengl as gl
        w, res = self.cell_gl, self.cell
        for it in list(w.items):
            w.removeItem(it)
        n, nh = res["n"], res["nh"]
        mesh = res.get("mesh")
        off = np.array([n / 2.0, n / 2.0, nh / 2.0], np.float32)
        if mesh is not None and len(mesh["faces"]):
            md = gl.MeshData(vertexes=mesh["verts"] - off, faces=mesh["faces"])
            item = gl.GLMeshItem(meshdata=md, color=(0.62, 0.65, 0.70, 1.0), shader="shaded", smooth=True)
            w.addItem(item)
        # the mid-plane x–z (y = n / 2): one quad per voxel, coloured by c; the struts' voxels left out
        sl = EU.mid_slice(res)
        zz, xx = np.nonzero(np.isfinite(sl))
        if zz.size:
            cols = self._lut[np.clip((sl[zz, xx] * 255).astype(int), 0, 255)].astype(np.float32) / 255.0
            v0 = np.column_stack([xx, np.zeros_like(xx), zz]).astype(np.float32)
            quad = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
            verts = (v0[:, None, :] + quad[None, :, :]).reshape(-1, 3)
            verts[:, 1] = n / 2.0
            verts -= off
            k = np.arange(zz.size) * 4
            faces = np.concatenate([np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 3])])
            fcol = np.concatenate([cols, cols])
            md = gl.MeshData(vertexes=verts, faces=faces, faceColors=fcol)
            w.addItem(gl.GLMeshItem(meshdata=md, smooth=False, shader=None, glOptions="opaque"))
        w.setCameraPosition(distance=1.9 * max(n, nh), elevation=16, azimuth=-62)
        w.setBackgroundColor(T.palette(self.theme)["surface_1"][:7])

    # ------------------------------------------------------------------ math
    def _fill_math(self) -> None:
        clear_layout(self.math_grid)
        if self.info is None:
            self._math_rows = []
            self.math_grid.addWidget(label("The equations appear with a design.", "muted"), 0, 0, 1, 2)
            return
        rows = EM.lines(self.info, self.cut, self.cell)
        self._math_rows = rows
        for i, r in enumerate(rows):
            k = label(r["label"], "muted")
            k.setToolTip(r["tip"])
            vv = _rich(r["html"])
            vv.setToolTip(r["tip"])
            self.math_grid.addWidget(k, i, 0, Qt.AlignmentFlag.AlignTop)
            self.math_grid.addWidget(vv, i, 1)

    # ------------------------------------------------------------------ battery
    def _battery_source(self) -> str:
        if self._battery_override is not None:
            return "card"
        if self.info is None:
            return "none"
        return "table" if self.info.get("battery_design") else "cut"

    def _battery_from_info(self) -> None:
        if self._pending is not None:                    # 1.4 (item 3): the battery check waits for the lattice
            self.battery.set_tiers([], self.profile)
            self.battery.status.setText(PENDING_BATTERY)
            return
        src = self._battery_source()
        if src == "card":
            d, prof = self._battery_override
            if self.eps_wall.isValid():
                self.battery._overrides["eps_wall"] = self._eps()
            self.battery.set_design(d, prof)
            return
        if src == "none":
            self.battery.set_tiers([], None)
            self.battery.status.setText(NEEDS_DESIGN)          # 1.4 (item 3): the step that comes first
            return
        tiers, how = ED.battery_tiers(self.info, self.cut, self.profile)
        note = {"table": "Transport per tier from the TauFactor table + the walls' pores.",
                "cut": "Transport from the diffusion map's cut (walls included).",
                "bruggeman": "Bruggeman ε^1.5 until the diffusion map is computed."}.get(how, "")
        self.battery.set_tiers(tiers, self.profile, note)

    def shutdown(self) -> None:
        """The page's teardown (its window's close, or the application's quit): the pools stop, the cut timer stops,
        then the plots are closed while their scenes live (`view2d.close_plots`). Safe to call twice."""
        from shiboken6 import isValid
        if not isValid(self):
            return
        if not self.bg._closed:
            self.bg.shutdown()
        self._cut_timer.stop()
        if self.battery._job is not None and self.battery._job.running:
            self.battery._job.cancel()
        from .view2d import close_plots
        close_plots(self)
