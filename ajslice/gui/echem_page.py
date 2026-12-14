"""
ajslice.gui.echem_page — the Echem tab (v1.3): how the electrolyte reaches the bottom of the design on screen.

Shown by the workspace in its "echem" mode while *Settings › Ink (electrode metrics) › Show Echem tab* is on.  Four
cards, all on the current design (a lattice, a generated shape, a sliced STL or an optimizer design):

* **Diffusion map** — a vertical cut (X or Y, position slider): the steady-state concentration from the separator side
  (top, c = 1) to the current collector (bottom, c = 0) in a perceptual colour map, flow lines along the flux (dense =
  high flux), printed walls muted, dead-end pores striped; τ, ε, D_eff / D0 and the dead-end share for the cut
  (`echem.diffusion`, in a worker thread).  1.9 (E1): beside the map, the whole part in 3D with the cut as a
  translucent plane that moves with the Cut buttons and the slider (`echem_inset`; seen from above without OpenGL).
* **Unit cell** — lattices: one periodic cell solved in 3D (`echem.unitcell`) with its struts and the concentration on
  the mid-plane (OpenGL; a 2D slice picture without it), checked against the TauFactor table.
* **Math** — the equations with this design's numbers (`echem.mathpanel`).
* **Battery check** — the PyBaMM half-cell (`BatteryPanel`, moved here from the lattice card) and the animated
  c_e(z, t) / local state of charge through the thickness (`ProfileView`; 1.9, E4: its own card across the page,
  the thickness on the horizontal axis, the concentration above the state of charge).

Nothing is written to disk.  Every number is a model or geometry result (est.); the explanations live in tooltips.

1.9: the map's domain is the cell (`echem.diffusion.electrode_domain`): it ends at the part's top, every unprinted
pixel below is electrolyte, and for a sliced model the pixels beyond the outermost printed material on the cut are
outside the cell, hatched and left out of the numbers; the map card says in one line what its tortuosity factor
measures (`tortuosity_text`).

1.9 (E3m): the diffusion map has two modes.  *Tortuosity* (as before): the pores alone, the material takes nothing.
*Penetration*: the printed material takes ions at the rate a C-rate asks for (`echem.penetration`), so contacts at
different heights matter — the map shows c / c0 with the material out of reach striped, a small plot beside it the share
of the material used per height, the tiles the penetration depth and the cut's utilisation.  The C-rates are the page's
own (`_c_rates`), D0 and c0 come from the battery check's parameter table, ε_wall from the page's field.

1.4: `set_pending(text)` — the lattice card's *Battery check* asked for a lattice that is still being
generated: the tab says so with a progress bar and the battery check waits (Run is greyed) until the lattice arrives
(`set_design`); a design without a 3D cell says why in one line (`no_cell_text`); with no design the battery card says
what to do first.

1.9 (rows E5, E5b): the battery card's inputs are the user's — the C-rates (a typed list, `parse_rates`), the material's
parameter set (*From the ink* reads the ink record, `battery.chemistry`; a set the maintainer has not checked is shown
with "parameters awaiting your check — not used" and Run stays greyed), a line on the electrolyte law in use and when to
switch it (`electrolyte_line`) and the ink record's areal loading beside the model's (`loading_line`).  `run_inputs()`
is the ONE place the tab hands a run its C-rates, parameters and set (the battery check reads it; so may any other run of
the tab).  Editing the wall porosity (here or in the parameter table) refreshes the map, the cell, the math and the
tiers and marks a battery result on screen as earlier.  Every edit is one undo step (`settingsEdited`) and is saved with
the project (`echem_state` / `apply_echem_state`).
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QTimer, Signal

from ..battery import chemistry as CH
from ..battery import model as BM
from ..echem import design as ED
from ..echem import diffusion as EDF
from ..echem import mathpanel as EM
from ..echem import penetration as EP
from ..echem import unitcell as EU
from . import echem_inset as EI
from . import tokens as T
from .battery_panel import BatteryPanel, ProfileView
from .tasks import Background
from .widgets import Card, MetricTile, NumberField, SegmentedControl, clear_layout, label, set_prop

log = logging.getLogger(__name__)

CMAP = "cividis"                 # perceptual, colour-blind safe, reads on light and dark surfaces
WALL_MIX = 0.5                   # printed walls: their concentration colour mixed this far toward grey
WALL_GREY = (128, 132, 140)
DEBOUNCE_MS = 150
NO_CELL = "No unit cell for this design"   # v1.3 fix round (2026-11-07): the card's one line (why: its tooltip)
#: 1.4: the battery card with no design — the step that comes first
NEEDS_DESIGN = "Needs a design: generate a lattice or slice a model."
#: 1.4: while the card's lattice is being generated
PENDING_MAP = "Generating the lattice — its map follows."
PENDING_BATTERY = "Waiting for the lattice."
#: 1.9 (E3m): the two modes of the diffusion map
MODE_TAU, MODE_PEN = "tau", "pen"
_TAU_TIP = ("Tortuosity: how the pores alone conduct from the separator side to the collector; the material takes "
            "nothing.")
_PEN_TIP = ("Penetration: the printed material takes ions at the C-rate's demand where it touches the electrolyte, "
            "so material near the separator is fed first. " + EP.ANSWERS + ".")
HEIGHT_PLOT_W = 170
_TABLE_CELLS_TIP = ("The 3D cell is solved for the computed table's cells: node and diamond trusses and X cells. "
                    "The diffusion map and the battery check work for every design.")
#: 1.9: outside the cell (beyond the outermost printed material on the cut) in the map: a light grey hatch
OUT_GREY = (150, 155, 165)
OUT_TIP = ("Outside the cell: beyond the outermost printed material on this cut, left and right. It is left out of "
           "the porosity and of the solve; the cell's edges carry no flux.")


def tortuosity_text(penetration: bool = False) -> tuple[str, str]:
    """(one line, tooltip) of what the map card's tortuosity factor measures (1.9).  `penetration`: the page also
    offers the penetration mode, the one where contacts at different heights matter."""
    line = "Electrolyte flux from separator to collector, down and sideways; the material does not react."
    tip = ("The tortuosity factor τ = ε D0 / D_eff measures how much the printed part slows the electrolyte's steady "
           "flux from the separator side (top, c = 1) to the current collector (bottom, c = 0), compared with free "
           "electrolyte. The electrolyte fills every unprinted space of the cell up to the part's top, gaps between "
           "bodies included, and moves down and sideways through it; the cell's outer edges carry no flux. The "
           "printed material does not react in this mode: it only blocks the electrolyte (its own pores carry some), "
           "so contacts at different heights do not change τ.")
    if penetration:
        tip += (" The penetration mode, where the material takes up ions at the C-rate, is the one where contacts at "
                "different heights matter.")
    return line, tip
#: 1.9 (E5): the C-rates the tab starts with — the battery check's own (`battery.model.DEFAULT_RATES`)
DEFAULT_RATES = tuple(float(c) for c in BM.DEFAULT_RATES)
#: the most C-rates one run takes (each is one more discharge, nine more with the critical thickness) [ASSUMED: a
#: bound of the field, it decides no result]
MAX_RATES = 8
#: an edit of the wall porosity becomes one undo step this long after the last keystroke (ours: UI timing); 1.9: the
#: map, the cell and the rest of the tab are computed again once, after the same pause (`_eps_timer`)
COMMIT_MS = 800
#: the wall porosity the tab starts with (`hsa.EPS_WALL_DEFAULT`, the FIB-SEM of the wavy wall)
EPS_WALL_START = 0.27
STALE = "Inputs changed since this result: run again to update it."
#: the battery card's status while the set in use may not run (the reason is the line under the inputs)
BLOCKED = "Run waits for a parameter set that may run (see Material)."
RATES_TIP = ("The C-rates of the battery check and of the H* lines: numbers, C/2 or 2C, separated by commas "
             f"(at most {MAX_RATES}). Enter applies them.")


def parse_rates(text: str) -> tuple[bool, tuple, str]:
    """(ok, rates ascending without repeats, why not) of a typed list: numbers or "C/2", "2C", separated by commas,
    semicolons or spaces; each above 0; one to MAX_RATES of them."""
    import re
    parts = [t for t in re.split(r"[,;\s]+", str(text or "").strip()) if t]
    if not parts:
        return False, (), "Type at least one C-rate."
    out = []
    for t in parts:
        u = t.upper()
        try:
            if u.startswith("C/"):
                v = 1.0 / float(u[2:])
            elif u.endswith("C"):
                v = float(u[:-1])
            else:
                v = float(u)
        except (ValueError, ZeroDivisionError):
            return False, (), f"“{t}” is not a C-rate (a number, C/2 or 2C)."
        if not math.isfinite(v) or v <= 0:
            return False, (), f"“{t}”: a C-rate is above 0."
        out.append(float(v))
    rates = tuple(sorted(set(out)))
    if len(rates) > MAX_RATES:
        return False, (), f"At most {MAX_RATES} C-rates in one run."
    return True, rates, ""


def rates_text(rates) -> str:
    return ", ".join(f"{float(c):g}" for c in rates)


def ce_range(result: Optional[dict]) -> Optional[tuple[float, float, float]]:
    """(lowest, highest c_e / c_e0 over the cathode and separator and the whole discharge, the C-rate of the lowest)
    of a battery result's profiles, or None."""
    lo_all, hi_all, at = None, None, None
    for C, p in ((result or {}).get("profiles") or {}).items():
        if not isinstance(p, dict) or p.get("error") or not len(p.get("c_e", [])):
            continue
        rel = np.asarray(p["c_e"], dtype=float) / float(p["c_e0"])
        lo, hi = float(np.nanmin(rel)), float(np.nanmax(rel))
        if lo_all is None or lo < lo_all:
            lo_all, at = lo, float(C)
        hi_all = hi if hi_all is None else max(hi_all, hi)
    return None if lo_all is None else (lo_all, hi_all, at)


def electrolyte_line(law: str, c_e0: float, result: Optional[dict] = None) -> tuple[str, str]:
    """(one line, tooltip) on the electrolyte law the check uses and when to switch it.  The law: Prada 2013's
    constant diffusivity (PyBaMM's Prada2013 set) or Valøen 2005's D(c) and κ(c) (PyBaMM's Xu2019 set).  A constant
    D holds while the salt concentration stays near its start; Valøen and Reimers measured D, κ and t+ as functions of
    the LiPF6 concentration and the temperature — so the switch is called for when the run's c_e moves far from its
    start (thick electrodes, high C-rates), which the last run's range shows."""
    rng = ce_range(result)
    molar = f"{float(c_e0) / 1000.0:g} M"
    if law == "Valoen":
        line = "Electrolyte: Valøen 2005, D(c) and κ(c) — for runs where cₑ moves far from its start"
    else:
        line = f"Electrolyte: Prada 2013, D constant — switch to Valøen 2005 when cₑ strays far from {molar}"
    if rng is not None:
        lo, hi, C = rng
        line = (f"Electrolyte: {'Valøen 2005' if law == 'Valoen' else 'Prada 2013, D constant'} · last run: cₑ "
                f"{lo * 100:.0f}–{hi * 100:.0f} % of its start ({C:g}C)")
    tip = ("Prada 2013 (PyBaMM's Prada2013 set): one electrolyte diffusivity, 2 × 10⁻¹⁰ m² s⁻¹, at every "
           "concentration; κ(c); t+ 0.36; 298 K. A constant D holds while the salt concentration stays near its start. "
           "Valøen & Reimers 2005 measured D, κ and t+ as functions of LiPF6 concentration and temperature "
           "(PC/EC/DMC; PyBaMM's Xu2019 set, t+ 0.38): pick Valoen under Electrolyte model in the parameter table when "
           "a run's cₑ moves far from its start — thick electrodes, high C-rates. Their measured ranges: "
           "[VERIFY: maintainer — the paper's PDF, doi 10.1149/1.1872737].")
    if rng is not None:
        tip += f" The last run's cₑ went from {rng[0] * 100:.1f} % to {rng[1] * 100:.1f} % of its start."
    return line, tip


def compute_loading(design: Any, profile: Any, ink: dict) -> dict:
    """The ink record's areal loading of the design (`electrode.electrode_metrics` with the ink; worker thread)."""
    from ..electrode import electrode_metrics
    m = electrode_metrics(design, profile, ink=dict(ink or {}))
    return {k: m.get(k) for k in ("areal_loading_mg_cm2", "active_loading_mg_cm2", "loading_status")}


def loading_line(ink_load: Optional[dict], q_model: Optional[float], ink: Optional[dict] = None) -> tuple[str, str]:
    """(one line, tooltip): the ink record's loading (mg cm⁻², from the design's solid volume, the ink's dried density
    and solids fraction) beside the model's (mAh cm⁻² theoretical, Q = F c_max f_AM (1 − ε̄) L)."""
    if ink_load and ink_load.get("areal_loading_mg_cm2") is not None:
        a = ink_load.get("active_loading_mg_cm2")
        ink_txt = f"ink {ink_load['areal_loading_mg_cm2']:.3g} mg cm⁻²" + (f" (active {a:.3g})" if a else "")
    elif ink and all(ink.get(k) is not None for k in ("dried_density_g_cm3", "solids_fraction")):
        ink_txt = "ink …"
    else:
        ink_txt = "ink — needs its dried density and solids fraction"
    mod_txt = f"model {q_model:.3g} mAh cm⁻²" if q_model is not None else "model —"
    tip = ("Ink: the design's solid volume × the ink record's dried density × its solids fraction, per footprint area "
           "(the Electrode card's areal loading; Settings › Ink holds the values). Model: the battery check's "
           "theoretical capacity of these tiers, F c_max f_AM (1 − ε̄) L, with the parameter set's c_max and active "
           "share. Turning one into the other needs the active material's specific capacity, which no checked source "
           "gives the program yet.")
    return f"Loading: {ink_txt} · {mod_txt}", tip


def no_cell_text(design: Any, info: Optional[dict] = None) -> tuple[str, str]:
    """(one line, tooltip) of the unit-cell card for a design with no 3D cell — what it is and why (1.4)."""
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


def compute_pen(cut: dict, c_rate: float, p: dict) -> dict:
    """1.9 (E3m): the penetration mode on the tortuosity map's cut (its pixels; no second rasterisation)."""
    return EP.penetration_map(cut, c_rate=c_rate, p=p)


def c_rate_text(c: float) -> str:
    return {0.5: "C/2", 0.25: "C/4", 0.1: "C/10", 0.2: "C/5"}.get(float(c), f"{float(c):g}C")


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
    out = phase == EDF.OUTSIDE                            # 1.9: outside the cell, not solved: a light hatch
    if out.any():
        hatch = out & (((ii - jj) % 8) < 2)
        rgba[out] = np.array(OUT_GREY + (60,), np.float32)
        rgba[hatch] = np.array(OUT_GREY + (190,), np.float32)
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


def _hatch_swatch(rgb, w: int = 14, h: int = 10) -> QtGui.QPixmap:
    """1.9: the legend of outside the cell — the map's light hatch (a faint fill, light stripes rising right)."""
    pm = QtGui.QPixmap(w, h)
    pm.fill(QtGui.QColor(*rgb, 60))
    p = QtGui.QPainter(pm)
    p.setPen(QtGui.QPen(QtGui.QColor(*rgb, 190), 1.5))
    for x in range(-h, w, 4):
        p.drawLine(x, h, x + h, 0)
    p.end()
    return pm


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #
class EchemPage(QtWidgets.QWidget):
    """The Echem tab (see the module docstring).  `set_design(design, profile)` with what the workspace shows;
    `set_battery_design(design_dict, profile)` from the lattice card's *Battery check*."""

    computed = Signal(str)                 # "prep" | "cut" | "cell" | "inset" (1.9) when a result is on screen
    settingsEdited = Signal(str, object, object)    # 1.9 (E5): one user edit (text, state before, state after)
    viewEdited = Signal()                  # 1.9: the user moved the map's view (mode, C-rate, cut axis or position)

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
        self.pen: Optional[dict] = None                 # 1.9 (E3m): the penetration mode's result on the same cut
        self.cell: Optional[dict] = None
        self._battery_override: Optional[tuple] = None
        self._pending: Optional[str] = None             # 1.4: a lattice being generated for this tab
        #: 1.9: True once the page offers the penetration mode (the tortuosity text then names it)
        self.penetration_offered = True                   # 1.9 (E3m): the penetration mode is on the map card
        self._dirty = False
        self._rates: tuple = DEFAULT_RATES                # 1.9 (E5): the C-rates of a run and of the H* lines
        self._material: str = CH.AUTO                     # 1.9 (E5b): the parameter set (auto = the ink's)
        self._ink: dict = {}                              # the ink (Settings › Ink) and the words of its record
        self._ink_texts: list = []
        self._ink_load: Optional[dict] = None
        self._state_base: Optional[dict] = None
        self._want_rate: Optional[float] = None           # 1.9: the map's C-rate picked (the user, a project)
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
        self._pen_timer = QTimer(self)                   # 1.9 (E3m): a C-rate or a parameter edit re-solves the mode
        self._pen_timer.setSingleShot(True)
        self._pen_timer.setInterval(DEBOUNCE_MS)
        self._pen_timer.timeout.connect(self._start_pen)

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
        self.eps_wall.editingFinished.connect(self._eps_finished)
        self._commit_timer = QTimer(self)                 # 1.9 (E5): typing in the field is one undo step
        self._commit_timer.setSingleShot(True)
        self._commit_timer.setInterval(COMMIT_MS)
        self._commit_timer.timeout.connect(lambda: self._commit_edit("Wall porosity"))
        self._eps_timer = QTimer(self)                    # 1.9: typing computes the tab again once, when it pauses
        self._eps_timer.setSingleShot(True)
        self._eps_timer.setInterval(COMMIT_MS)
        self._eps_timer.timeout.connect(self._eps_apply)
        head.addWidget(self.eps_wall)
        v.addLayout(head)
        self.busy_bar = QtWidgets.QProgressBar()             # 1.4: the lattice is being generated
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
        self._build_plane_inset()                     # 1.9 (E1): the cut's plane in 3D, beside the map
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
        self.battery = BatteryPanel()
        self.battery.ptable.itemChanged.connect(self._pen_param_edited)      # after the panel's own handler
        self.profile_view = ProfileView()
        self.battery.resultReady.connect(self.profile_view.set_result)
        self.battery.resultReady.connect(self._battery_result)
        self.battery.paramEdited.connect(self._battery_param_edited)
        self.battery.inputs_provider = self.run_inputs           # 1.9 (E5): Run takes the tab's inputs
        self.battery_card.body.addWidget(self._build_inputs())
        self.battery_card.body.addWidget(self.battery)
        v.addWidget(self.battery_card)
        # 1.9 (E4): the through-thickness plot is a card of its own across the page's full width (was: beside the
        # panel, half the card)
        self.profile_card = Card("Through the thickness")
        self.profile_card.title.setToolTip("The battery check's discharge through the electrode's thickness: the "
                                           "electrolyte above, the local state of charge below (model).")
        self.profile_card.body.addWidget(self.profile_view)
        v.addWidget(self.profile_card)
        v.addStretch(1)
        self.set_theme(theme)
        self._show_empty()
        self._apply_chemistry()
        self._state_base = self.echem_state()

    # ------------------------------------------------------------------ 1.9 (E5, E5b): the battery card's inputs
    def _build_inputs(self) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label("Material", "muted"))
        self.material = QtWidgets.QComboBox()
        self.material.setToolTip("The positive electrode's parameter set. From the ink: the material the ink record or "
                                 "the preset names (no material named: LFP, as before). A set runs once its sources "
                                 "are checked; until then it is listed as unchecked and not used.")
        self.material.addItem("From the ink", CH.AUTO)
        for name in CH.names():
            self.material.addItem(self._material_item(name), name)
        self.material.currentIndexChanged.connect(self._material_picked)
        row.addWidget(self.material)
        row.addSpacing(12)
        row.addWidget(label("C-rates", "muted"))
        self.rates = QtWidgets.QLineEdit(rates_text(self._rates))
        self.rates.setObjectName("echemRates")
        self.rates.setToolTip(RATES_TIP)
        self.rates.setMinimumWidth(180)
        self.rates.editingFinished.connect(self._rates_edited)
        self.rates.textEdited.connect(self._rates_typing)
        row.addWidget(self.rates, 1)
        row.addStretch(1)
        v.addLayout(row)
        self.params_line = label("", "caption")
        self.electrolyte_line = label("", "caption")
        self.loading_line = label("", "caption")
        for w in (self.params_line, self.electrolyte_line, self.loading_line):
            v.addWidget(w)
        return box

    @staticmethod
    def _material_item(name: str) -> str:
        return CH.get(name).get("label", name) + ("" if CH.runnable(name) else " · unchecked")

    def run_inputs(self) -> dict:
        """1.9 (E5, E5b) — THE one place the tab hands a run its inputs: {"c_rates" (ascending), "params" (the
        battery parameters the user edited, the wall porosity among them, for `battery.params.values`), "eps_wall",
        "chemistry" (the parameter set's name, None for an NMC whose ratio the ink does not name), "how", "runs" (may
        it run), "line" (the tab's plain line)}.  The battery check's Run reads it (`BatteryPanel.inputs_provider`)."""
        name, how = self._chemistry()
        runs, line = CH.status(name, how)
        return {"c_rates": tuple(self._rates), "params": dict(self.battery._overrides), "eps_wall": self._eps(),
                "chemistry": name, "how": how, "runs": runs, "line": line}

    def _chemistry(self) -> tuple[Optional[str], str]:
        prof_label = str(getattr(self.profile, "preset_label", "") or "")
        return CH.resolve(self._material, *self._ink_texts, prof_label)

    def _apply_chemistry(self) -> None:
        """The set in use → its line, Run allowed or greyed, the first item's text, the loading line."""
        name, how = self._chemistry()
        runs, line = CH.status(name, how)
        self.params_line.setText(line)
        self.params_line.setToolTip(self._set_tip(name))
        if self._pending is None:
            self.battery.set_blocked(None if runs else BLOCKED)
        auto = self.material.findData(CH.AUTO)
        if auto >= 0:
            self.material.setItemText(auto, f"From the ink ({CH.get(name)['label']})" if name else "From the ink")
        self._fill_electrolyte()
        self._fill_loading()

    @staticmethod
    def _set_tip(name: Optional[str]) -> str:
        if name is None:
            return "NMC sets differ by their nickel, manganese and cobalt shares; the one set here is NMC811."
        s = CH.get(name)
        n_found = sum(1 for r in s["rows"] if r.get("value") is not None or r.get("function"))
        return (f"{s.get('material', name)} · parameters from {s.get('source_line', '')}; {n_found} of {len(s['rows'])} "
                "values have a source in the data file (docs/reference/echem-parameters.md lists each with its table). "
                + ("The set the battery check has always run; its sources still wait for your check."
                   if s.get("builtin") else "Not used until its sources are checked and its values filled."))

    def _fill_electrolyte(self) -> None:
        from ..battery import params as BPm
        vals = BPm.values(self.battery._overrides)
        line, tip = electrolyte_line(str(vals.get("electrolyte")), float(vals.get("c_e0") or 0.0), self.battery.result)
        self.electrolyte_line.setText(line)
        self.electrolyte_line.setToolTip(tip)

    def _fill_loading(self) -> None:
        name, _how = self._chemistry()
        q = None
        tiers = getattr(self.battery, "tiers", None) or []
        if tiers and name is not None:
            try:
                q = BM.theoretical_mAh_cm2(tiers, name)
            except (KeyError, TypeError, ValueError):
                q = None
        line, tip = loading_line(self._ink_load, q, self._ink)
        self.loading_line.setText(line)
        self.loading_line.setToolTip(tip)

    def _start_loading(self) -> None:
        self._ink_load = None
        ink = {k: v for k, v in (self._ink or {}).items() if k != "name"}
        if self.design is not None and all(ink.get(k) is not None for k in ("dried_density_g_cm3", "solids_fraction")):
            self.bg.submit("load", compute_loading, self.design, self.profile, ink, on_done=self._on_loading,
                           on_error=lambda e: self._failed("loading", e))
        self._fill_loading()

    def _on_loading(self, res: dict) -> None:
        self._ink_load = res
        self._fill_loading()

    def set_ink(self, ink: Optional[dict], texts=()) -> None:
        """The ink on the window (Settings › Ink: its values and name) and the words its record names a material with
        (`battery.chemistry.texts_of_record`).  The set *From the ink* follows; the ink's loading is computed again."""
        self._ink = dict(ink or {})
        self._ink_texts = [str(t) for t in ([texts] if isinstance(texts, str) else (texts or ())) if t]
        if self._ink.get("name") and self._ink["name"] not in self._ink_texts:
            self._ink_texts.insert(0, str(self._ink["name"]))
        self._apply_chemistry()
        self._start_loading()

    def _material_picked(self, _i: int) -> None:
        key = self.material.currentData() or CH.AUTO
        if key == self._material:
            return
        self._material = str(key)
        self._apply_chemistry()
        self._commit_edit("Material")

    def _rates_typing(self, text: str) -> None:
        ok, _r, msg = parse_rates(text)
        set_prop(self.rates, "invalid", "false" if ok else "true")
        self.rates.setToolTip(RATES_TIP if ok else msg)

    def _rates_edited(self) -> None:
        ok, rates, _msg = parse_rates(self.rates.text())
        if not ok:
            return                                     # the field stays red; the last valid rates stand
        self.set_rates(rates)
        self._commit_edit("C-rates")

    def set_rates(self, rates) -> None:
        """The C-rates (tests, a project, undo): the field, the H* lines; a battery result on screen is earlier."""
        rates = tuple(sorted(set(float(c) for c in rates)))
        changed = rates != self._rates
        self._rates = rates
        self.rates.blockSignals(True)
        self.rates.setText(rates_text(rates))
        self.rates.blockSignals(False)
        set_prop(self.rates, "invalid", "false")
        self.rates.setToolTip(RATES_TIP)
        if changed:
            self._fill_math()
            self.battery.mark_stale(STALE)
            if self.rate_box.count():                       # 1.9 (E3m): the penetration mode offers the same rates
                self._fill_rates()
                if self.mode() == MODE_PEN:
                    self._pen_timer.start()

    def _battery_param_edited(self, key: str, val: Any) -> None:
        """An edit in the parameter table: the wall porosity is the header's field too (the map, the cell and the
        tiers follow); the electrolyte model changes the line under the inputs.  One undo step."""
        if key == "eps_wall":
            self.eps_wall.setValue(float(val))
            self._eps_changed(commit=False)
        if key == "d0_panel":                          # 1.9: the math card's H* rows take the edited D0
            self._fill_math()
        self._fill_electrolyte()
        self.battery.mark_stale(STALE)
        self._commit_edit("Battery parameter")

    def _battery_result(self, _res: dict) -> None:
        self._fill_electrolyte()

    # ---- the edits as data (the project, undo)
    @staticmethod
    def default_state() -> dict:
        return {"c_rates": list(DEFAULT_RATES), "eps_wall": EPS_WALL_START, "material": CH.AUTO, "params": {}}

    def echem_state(self) -> dict:
        """The tab's edits as plain data: C-rates, wall porosity, material, the battery parameters edited."""
        params = {k: v for k, v in self.battery._overrides.items() if k != "eps_wall"}
        return {"c_rates": [float(c) for c in self._rates], "eps_wall": float(self._eps()),
                "material": str(self._material), "params": params}

    def apply_echem_state(self, st: Optional[dict]) -> None:
        """Put `echem_state` back (a project, undo / redo) without recording a step; None = the defaults."""
        d = dict(self.default_state())
        d.update({k: v for k, v in (st or {}).items() if k in d})
        self._commit_timer.stop()
        eps = float(d["eps_wall"])
        keep_eps = "eps_wall" in self.battery._overrides or abs(eps - EPS_WALL_START) > 1e-12
        self.battery._overrides = {k: v for k, v in dict(d.get("params") or {}).items() if k != "eps_wall"}
        if keep_eps:
            self.battery._overrides["eps_wall"] = eps
        self.battery._fill_params()
        ok, rates, _m = parse_rates(rates_text(d["c_rates"]))
        self.set_rates(rates if ok else DEFAULT_RATES)
        mat = str(d.get("material") or CH.AUTO)
        self._material = mat if (mat == CH.AUTO or mat in CH.names()) else CH.AUTO
        i = self.material.findData(self._material)
        self.material.blockSignals(True)
        self.material.setCurrentIndex(max(0, i))
        self.material.blockSignals(False)
        if abs(eps - self._eps()) > 1e-12:
            self.eps_wall.setValue(eps)
            self._eps_changed(commit=False)
        self._apply_chemistry()
        self._fill_math()                                # 1.9: the H* rows follow a D0 put back
        self._state_base = self.echem_state()

    # ---- 1.9: the map's view as data (the project): its mode, its C-rate, the cut's axis and position
    @staticmethod
    def default_view_state() -> dict:
        """The view a new page shows: Tortuosity, the default C-rate (None: the page's own pick), a cut along x in the
        middle of the footprint."""
        return {"mode": MODE_TAU, "c_rate": None, "axis": "x", "pos": 0.5}

    def view_state(self) -> dict:
        """The map's view as plain data: the mode, the C-rate picked (None while none was picked: the page's default),
        the cut's axis and its position (0 – 1 across the footprint, as the slider)."""
        return {"mode": self.mode(), "c_rate": None if self._want_rate is None else float(self._want_rate),
                "axis": self.axis.current(), "pos": round(self.pos.value() / self.pos.maximum(), 6)}

    def apply_view_state(self, st: Optional[dict]) -> None:
        """Put `view_state` back (a project) without a `viewEdited`; None = the defaults.  The cut is solved again
        when it moved and a design is on screen; the penetration mode is solved as when it is picked."""
        d = dict(self.default_view_state())
        d.update({k: v for k, v in (st or {}).items() if k in d})
        axis = d["axis"] if d["axis"] in ("x", "y") else "x"
        try:
            frac = min(1.0, max(0.0, float(d["pos"])))
        except (TypeError, ValueError):
            frac = 0.5
        try:
            self._want_rate = float(d["c_rate"]) if d["c_rate"] is not None else None
        except (TypeError, ValueError):
            self._want_rate = None
        pos = int(round(frac * self.pos.maximum()))
        moved = axis != self.axis.current() or pos != self.pos.value()
        self.axis.set_current(axis)
        self.pos.blockSignals(True)
        self.pos.setValue(pos)
        self.pos.blockSignals(False)
        self._pos_text()
        if self.rate_box.count() and self._want_rate is not None:
            i = self.rate_box.findData(self._want_rate)
            if i >= 0 and i != self.rate_box.currentIndex():
                self.rate_box.blockSignals(True)
                self.rate_box.setCurrentIndex(i)
                self.rate_box.blockSignals(False)
                if self.mode() == MODE_PEN:
                    self._pen_timer.start()
        mode = d["mode"] if d["mode"] in (MODE_TAU, MODE_PEN) else MODE_TAU
        if mode != self.mode():
            self.mode_seg.set_current(mode)
            self._mode_picked(mode)
        if moved and self.layers is not None:
            self._cut_timer.start()

    def _commit_edit(self, what: str) -> None:
        """One user edit → `settingsEdited(text, before, after)` (nothing when the state did not change)."""
        self._commit_timer.stop()
        after = self.echem_state()
        before = self._state_base
        self._state_base = after
        if before is not None and before != after:
            self.settingsEdited.emit(f"Echem: {what}", before, after)

    # ------------------------------------------------------------------ cards
    def _build_map_card(self) -> Card:
        card = Card("Diffusion map")
        card.title.setToolTip("Steady-state diffusion on a vertical cut: c = 1 at the separator side (flat, at the "
                              "part's top), c = 0 at the current collector (bottom), no flux through the cell's "
                              "edges. Outside the cell is left out.")
        self.map_what = label("", "caption")             # 1.9: what the tortuosity factor measures, one line
        card.body.addWidget(self.map_what)
        # 1.9 (E3m): the map's mode and the penetration mode's C-rate, in the card's head
        self.mode_seg = SegmentedControl([(MODE_TAU, "Tortuosity", None, _TAU_TIP),
                                          (MODE_PEN, "Penetration", None, _PEN_TIP)], current=MODE_TAU)
        self.mode_seg.changed.connect(self._mode_picked)
        self.mode_seg.changed.connect(lambda _k: self.viewEdited.emit())
        card.add_head_widget(self.mode_seg)
        self.rate_lbl = label("C-rate", "muted")
        self.rate_box = QtWidgets.QComboBox()
        self.rate_box.setToolTip("The C-rate the printed material is discharged at (the page's C-rates).")
        self.rate_box.currentIndexChanged.connect(lambda _i: self._rate_picked())
        self.rate_box.currentIndexChanged.connect(lambda _i: self.viewEdited.emit())
        card.add_head_widget(self.rate_lbl)
        card.add_head_widget(self.rate_box)
        self.rate_lbl.hide()
        self.rate_box.hide()
        ctl = QtWidgets.QHBoxLayout()
        ctl.addWidget(label("Cut", "muted"))
        self.axis = SegmentedControl([("x", "X", None, "A cut along x (the plane y = const)"),
                                      ("y", "Y", None, "A cut along y (the plane x = const)")], current="x")
        self.axis.changed.connect(lambda _k: self._cut_timer.start())
        self.axis.changed.connect(lambda _k: self.viewEdited.emit())
        ctl.addWidget(self.axis)
        self.pos = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.pos.setRange(0, 200)
        self.pos.setValue(100)
        self.pos.setToolTip("Where the cut crosses the footprint")
        self.pos.valueChanged.connect(lambda _v: (self._pos_text(), self._cut_timer.start()))
        self.pos.valueChanged.connect(lambda _v: self.viewEdited.emit())
        ctl.addWidget(self.pos, 1)
        self.pos_lbl = label("", "value")
        self.pos_lbl.setMinimumWidth(90)
        ctl.addWidget(self.pos_lbl)
        card.body.addLayout(ctl)
        self.mode_line = label(EP.ANSWERS, "caption")          # 1.9 (E3m): what the penetration mode answers
        self.mode_line.setToolTip(_PEN_TIP)
        self.mode_line.hide()
        card.body.addWidget(self.mode_line)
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
        mrow = QtWidgets.QHBoxLayout()                          # 1.9 (E3m): the map, and beside it the use per height
        self.map_row = mrow                                     # 1.9 (E1): the inset joins this row
        mrow.setSpacing(8)
        mrow.addWidget(self.map_stack, 1)
        self.height_box = QtWidgets.QWidget()
        hb = QtWidgets.QVBoxLayout(self.height_box)
        hb.setContentsMargins(0, 0, 0, 0)
        self.height_plot = pg.PlotWidget()                      # same top and bottom as the map: heights line up
        self.height_plot.setMinimumHeight(300)
        self.height_plot.setFixedWidth(HEIGHT_PLOT_W)
        self.height_plot.hideButtons()
        self.height_plot.setMouseEnabled(x=False, y=False)
        self.height_plot.setLabel("bottom", "Used per height (%)")
        self.height_plot.getAxis("left").enableAutoSIPrefix(False)
        self.height_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.height_plot.setXRange(0.0, 100.0, padding=0.02)
        self.height_plot.setToolTip("Solid: the share of the printed material's capacity reached per height at this "
                                    "C-rate. Dashed: the electrolyte's mean c / c0 per height. Dotted: the "
                                    "penetration depth.")
        self.map_plot.getViewBox().sigYRangeChanged.connect(self._follow_map_y)
        hb.addWidget(self.height_plot, 1)
        self.height_box.hide()
        mrow.addWidget(self.height_box)
        card.body.addLayout(mrow, 1)
        leg = QtWidgets.QHBoxLayout()
        leg.setSpacing(6)
        self.leg_grad = QtWidgets.QLabel()
        self.leg_grad.setPixmap(_gradient_pixmap(self._lut))
        self.leg_grad.setToolTip("Concentration c / c_separator: 0 at the collector, 1 at the separator side.")
        self.leg_c = label("c  0", "caption")
        leg.addWidget(self.leg_c)
        leg.addWidget(self.leg_grad)
        leg.addWidget(label("1", "caption"))
        leg.addSpacing(12)
        self._leg: dict = {}                                      # 1.9 (E3m): the entries the modes retext
        for text, pm, tip in (("Printed wall", _swatch(WALL_GREY), "Printed lines: electrolyte only in their pores "
                                                                   "(D0 · ε_wall^1.5); colour muted."),
                              ("Dead-end", _swatch((90, 90, 90), stripes=True), "Channel pores whose flux is below "
                                                                                "1 % of the mean: the electrolyte "
                                                                                "stands still there."),
                              ("Flow lines", None, "Each line carries the same share of the flux: dense lines = high "
                                                   "flux."),
                              ("Outside the cell", _hatch_swatch(OUT_GREY), OUT_TIP)):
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
            self._leg[text] = (sw, tl, tip)
            if text == "Outside the cell":                # 1.9: shown when the cut has some
                self.leg_out = (sw, tl)
        leg.addStretch(1)
        card.body.addLayout(leg)
        tiles = QtWidgets.QHBoxLayout()
        self.t_tau = MetricTile("Tortuosity", "—")
        self.t_eps = MetricTile("Porosity", "—")
        self.t_deff = MetricTile("Transport", "—")
        self.t_dead = MetricTile("Dead-end pores", "—")
        for t, tip in ((self.t_tau, "τ = ε D0 / D_eff (TauFactor's tortuosity factor)"),
                       (self.t_eps, "ε: the electrolyte's share of the cell on the cut (channels + ε_wall × walls; "
                                    "outside the cell left out)"),
                       (self.t_deff, "D_eff / D0 through the thickness on this cut"),
                       (self.t_dead, "Channel pores with flux below 1 % of the mean")):
            t.setToolTip(tip)
            tiles.addWidget(t)
        card.body.addLayout(tiles)
        self.map_status = label("", "caption")
        self.hover = label("", "caption")
        card.body.addWidget(self.hover)
        card.body.addWidget(self.map_status)
        self._show_out_legend(False)
        self._set_tau_text()
        return card

    def _set_tau_text(self) -> None:
        """1.9: the card's line on what the tortuosity factor measures (and its tooltip, on the line and the tile)."""
        line, tip = tortuosity_text(bool(getattr(self, "penetration_offered", False)))
        self.map_what.setText(line)
        self.map_what.setToolTip(tip)
        self._tau_tip = tip
        self.t_tau.setToolTip(tip)

    def _show_out_legend(self, on: bool) -> None:
        for w in getattr(self, "leg_out", ()):
            w.setVisible(bool(on))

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
        for w in (self.map_plot, self.cell_slice, self.height_plot):
            w.setBackground(p["surface_1"])
            for ax in ("left", "bottom"):
                a = w.getAxis(ax)
                a.setPen(p["text_muted"])
                a.setTextPen(p["text_muted"])
        self.battery.retheme(theme)
        self.profile_view.retheme(theme)
        self.inset.retheme(theme)
        if self.cell_gl is not None:
            self.cell_gl.setBackgroundColor(p["surface_1"][:7])
        if self.pen is not None:
            self._draw_height()
        self.setStyleSheet(f"#echemPage, #echemBody {{ background: {p['bg_app'][:7]}; }}")

    def retheme(self, theme: str) -> None:                          # the window's re-theme walk
        self.set_theme(theme)

    def set_design(self, design: Any, profile: Any = None) -> None:
        """The design on screen (None = nothing): recomputed when the tab is visible (or `refresh()`)."""
        arrived = self._pending is not None and design is not None
        if arrived:
            self._end_pending()                                # 1.4: the awaited lattice arrived
        if design is self.design and (profile is None or profile is self.profile):
            if arrived:
                self._restore()
            return
        self.design = design
        self.profile = profile if profile is not None else getattr(design, "profile", None)
        self._battery_override = None
        self.layers = self.info = self.cut = self.cell = None
        self.pen = None
        self._pen_timer.stop()
        self._ink_load = None
        for s in ("prep", "cut", "cell", "pen", "load"):
            self.bg.supersede(s)
        self._apply_chemistry()                           # 1.9 (E5b): the preset may name the material
        if design is None:
            self._show_empty()
            self._battery_from_info()
            return
        self._dirty = True
        if self.isVisible() or arrived:                       # 1.4: asked for, so computed at once
            self.refresh()

    def set_battery_design(self, design: Optional[dict], profile: Any = None) -> None:
        """The lattice card's design (`battery.tiers` format) for the battery check, until another design comes."""
        self._battery_override = (design, profile) if design else None
        self._battery_from_info()

    # ------------------------------------------------------------------ 1.4: a lattice on its way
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
        if self._eps_timer.isActive():                  # 1.9: a porosity typed just now is computed first
            self._eps_timer.stop()
            self._eps_apply()
        if self._cut_timer.isActive():
            self._cut_timer.stop()
            self._start_cut()
        if self._pen_timer.isActive():
            self._pen_timer.stop()
            self._start_pen()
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
                "map_shown": self.map_stack.currentIndex() == 0,
                "outside": int((self.cut or {}).get("n_outside") or 0),
                # 1.9 (E3m): the penetration mode
                "mode": self.mode(), "c_rate": self.c_rate(), "pen_depth": (self.pen or {}).get("depth_um"),
                "pen_util": (self.pen or {}).get("util"),
                "pen_rows": len((self.pen or {}).get("util_z") if self.pen is not None else ()),
                "c_rates": tuple(self._rates), "chemistry": self._chemistry()[0], "params_line": self.params_line.text()}

    _math_rows: list = []

    # ------------------------------------------------------------------ events
    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        if self._dirty:
            self.refresh()

    def _eps(self) -> float:
        v = self.eps_wall.value()
        return float(v) if v is not None else 0.27

    def _eps_changed(self, commit: bool = True) -> None:
        """A new wall porosity: the parameter table at once; the map, the cell and the battery tiers computed again.
        Typed (`commit`): once, after the typing pauses for `COMMIT_MS` (or when the field is left) — not on every
        keystroke; set by a project, undo or the parameter table (not `commit`): at once."""
        if not self.eps_wall.isValid():
            return
        self.battery._overrides["eps_wall"] = self._eps()
        self.battery._fill_params()
        self.battery.mark_stale(STALE)                  # 1.9 (E5): a result on screen is for the earlier porosity
        if commit:
            self._commit_timer.start()                  # one undo step when the typing stops (or the field is left)
            self._eps_timer.start()
            return
        self._eps_timer.stop()
        self._eps_apply()

    def _eps_apply(self) -> None:
        """The tab computed again for the wall porosity in the field (the design's map and cell, else the battery)."""
        if self.design is not None:
            self.refresh()
        else:
            self._battery_from_info()

    def _eps_finished(self) -> None:
        """The field is left (or Enter): a recompute still waiting for the pause runs now; the edit is one step."""
        if self._eps_timer.isActive():
            self._eps_timer.stop()
            self._eps_apply()
        self._commit_edit("Wall porosity")

    def _pos_text(self) -> None:
        self._update_plane()                                     # 1.9 (E1): the inset's plane is where this says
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
        self._start_loading()                             # 1.9 (E5): the ink's loading of this design
        self.subtitle.setText(f"{self.info['label']} · {self.info['height_um']:,.0f} µm tall"
                              + (f" · ρ̄ {self.info['density']:.3f}" if self.info.get("density") else ""))
        self.subtitle.setToolTip(f"Sections from: {self.layers.get('source', '')}. The cut uses the design's "
                                 "sections; the printed beads may be wider.")
        if self.layers.get("footprint") is None:
            self._show_empty("Nothing is printed in this design.")
            return
        self.map_stack.setCurrentIndex(0)
        self._pos_text()
        self._fill_rates()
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
        if self.mode() == MODE_PEN:                  # 1.9 (E3m): the map shows the penetration mode on this cut
            self._start_pen()
        else:
            self._show_cut(res)
        self._fill_math()
        if self._battery_source() == "cut":
            self._battery_from_info()
        self.computed.emit("cut")

    def _show_cut(self, res: dict) -> None:
        """The tortuosity mode on screen: the map, its tiles and its status line (as before 1.9)."""
        self._draw_map()
        ch = res.get("channels") or {}
        n_out = int(res.get("n_outside") or 0)
        self.t_tau.set("Tortuosity", f"{res['tau']:.3f}" if math.isfinite(res["tau"]) else "∞",
                       "τ = ε D0 / D_eff on this cut (TauFactor's tortuosity factor; walls conduct). Channels only: "
                       f"{ch.get('tau', float('nan')):.3f}. " + getattr(self, "_tau_tip", ""))
        self.t_eps.set("Porosity", f"{res['eps']:.3f}",
                       f"Electrolyte share of the cell on the cut: channels {res['eps_channel']:.3f} + ε_wall × walls."
                       + (" Outside the cell is left out." if n_out else ""))
        self.t_deff.set("Transport", f"{res['deff_ratio']:.3f}",
                        "D_eff / D0 = total flux × thickness / (width × D0 × Δc) on this cut.")
        self.t_dead.set("Dead-end pores", f"{res['dead_share'] * 100:.1f} %",
                        "Share of the channel pores with flux below 1 % of the mean flux, or no path to a face.",
                        status="warn" if res["dead_share"] > 0.05 else None)
        coarse = " · coarse pixels" if res.get("coarse") else ""
        rows = f" · {res['rows_per_px']} layers per row" if res.get("rows_per_px", 1) > 1 else ""
        outside = f" · {res.get('outside_share', 0.0) * 100:.0f} % outside the cell" if n_out else ""
        self.map_status.setText(f"{res['phase'].shape[1]} × {res['phase'].shape[0]} pixels of {res['du_um']:.1f} × "
                                f"{res['dz_um']:.1f} µm{rows}{coarse}{outside} · {res['seconds']:.1f} s")
        self._show_out_legend(n_out > 0)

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
        self._show_out_legend(False)
        self.height_plot.clear()
        self._show_no_cell()
        self._fill_math()

    def _show_no_cell(self) -> None:
        """v1.3 fix round (2026-11-07): no cell — the card's one short line ("No unit cell for this design", the
        message page); why is its tooltip.  1.4: the line names the design's own reason (`no_cell_text`)."""
        line, tip = no_cell_text(self.design, self.info)
        self.cell_msg.setText(line)
        self.cell_msg.setToolTip(tip)
        self.cell_stack.setCurrentIndex(1)
        self.cell_tiles.setVisible(False)
        self.cell_view_seg.setVisible(False)
        for t, n in ((self.c_tau, "3D cell"), (self.c_tab, "Table"), (self.c_dev, "Difference")):
            t.set(n, "—")
        self.cell_status.setText("")

    def _shown(self) -> Optional[dict]:
        """The result the map shows: the penetration mode's when it is picked and computed, else the cut's."""
        if self.mode() == MODE_PEN and self.pen is not None:
            return self.pen
        return self.cut

    def _draw_map(self) -> None:
        res = self._shown()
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
        if getattr(self, "_depth_item", None) is not None:
            self.map_plot.removeItem(self._depth_item)
            self._depth_item = None
        if res.get("mode") == "penetration" and res.get("depth_um") is not None:   # 1.9 (E3m): the depth reached
            self._depth_item = pg.InfiniteLine(pos=H - float(res["depth_um"]), angle=0, movable=False,
                                               pen=pg.mkPen((255, 255, 255, 200), width=1.5,
                                                            style=Qt.PenStyle.DashLine))
            self.map_plot.addItem(self._depth_item)
        self.map_plot.setLabel("bottom", f"{res['axis']} (µm)")
        self.map_plot.setXRange(res["u_left_um"], res["u_left_um"] + W, padding=0.01)
        self.map_plot.setYRange(0.0, H, padding=0.02)
        self.map_plot.setBackground(p["surface_1"])

    def _map_hover(self, pos) -> None:
        res = self._shown()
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
        if res.get("mode") == "penetration":             # 1.9 (E3m)
            if ph == EDF.WALL and bool(res["dead"][i, j]):
                what = "printed wall, out of reach"
            val = f" · c / c0 {c:.3f}" if np.isfinite(c) else ""
            self.hover.setText(f"{res['axis']} {u:,.0f} µm · z {z:,.1f} µm · {what}{val}")
            return
        if ph == EDF.CHANNEL and bool(res["dead"][i, j]):
            what = "dead-end pore"
        elif ph == EDF.OUTSIDE:
            what = "outside the cell (not solved)"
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

    # ------------------------------------------------------------------ 1.9 (E3m): the penetration mode
    def mode(self) -> str:
        """The map's mode: "tau" (tortuosity, the pores alone) or "pen" (penetration at a C-rate)."""
        return self.mode_seg.current()

    def set_mode(self, mode: str) -> None:
        """Pick the map's mode (tests, the shell); the penetration mode is solved at once when a cut is there."""
        self.mode_seg.set_current(mode)
        self._mode_picked(mode)

    def c_rate(self) -> Optional[float]:
        d = self.rate_box.currentData()
        return float(d) if d is not None else None

    def set_c_rate(self, c: float) -> None:
        """Pick one of the page's C-rates (tests, the shell); re-solved at once."""
        i = self.rate_box.findData(float(c))
        if i < 0:
            raise ValueError(f"{c:g}C is not one of the page's C-rates {self._c_rates()}")
        self._want_rate = float(c)                       # 1.9: the view keeps it (a project)
        self.rate_box.blockSignals(True)
        self.rate_box.setCurrentIndex(i)
        self.rate_box.blockSignals(False)
        self._start_pen()

    def _c_rates(self) -> tuple:
        """The page's C-rates — the one place the penetration mode reads them from: the tab's typed C-rates (E5), as
        the battery check and the math panel's H* rows use them."""
        return tuple(float(c) for c in self._rates)

    def _fill_rates(self) -> None:
        cur = self.c_rate()
        rates = self._c_rates()
        self.rate_box.blockSignals(True)
        self.rate_box.clear()
        for c in rates:
            self.rate_box.addItem(c_rate_text(c), c)
        want = self._want_rate                           # 1.9: the rate picked (the user, a project), when listed
        pick = cur if cur in rates else (want if want in rates else
                                         (EP.DEFAULT_C_RATE if EP.DEFAULT_C_RATE in rates else rates[0]))
        self.rate_box.setCurrentIndex(rates.index(pick))
        self.rate_box.blockSignals(False)

    def _pen_params(self) -> dict:
        """ε_wall from the page's field, α as the map used it, D0 and c0 from the battery check's parameter table,
        c_max and f_AM from the material's parameter set (E5b): LFP's as before; a set awaiting its check is refused
        with the tab's line, as the battery check refuses it."""
        from .. import hsa
        from ..battery import params as BP
        alpha = float((self.cut or {}).get("alpha", hsa.ALPHA_DEFAULT))
        name, how = self._chemistry()
        runs, line = CH.status(name, how)
        if not runs:
            raise CH.Unrunnable(line)
        p = EP.params_from_page(self._eps(), alpha, BP.values(self.battery._overrides))
        if not CH.get(name).get("builtin"):
            rc = CH.run_constants(name)
            p = EP.params(eps_wall=p["eps_wall"], alpha=p["alpha"], d0=p["d0"], c0=p["c0"], cmax=rc["c_max"],
                          f_am=rc["f_am"])
        p["material"] = CH.get(name).get("label") or name
        return p

    def _mode_picked(self, mode: str) -> None:
        pen = mode == MODE_PEN
        for w in (self.rate_lbl, self.rate_box, self.mode_line, self.height_box):
            w.setVisible(pen)
        self.map_what.setVisible(not pen)                # 1.9: the tortuosity line; the mode line says what pen answers
        self._legend_for_mode(pen)
        if pen:
            if self.rate_box.count() == 0:
                self._fill_rates()
            self._start_pen()
        else:
            self._pen_timer.stop()
            self.bg.supersede("pen")
            if self.cut is not None:
                self._show_cut(self.cut)
            self._fill_math()

    def _legend_for_mode(self, pen: bool) -> None:
        self.leg_c.setText("c / c0  0" if pen else "c  0")
        self.leg_grad.setToolTip("Concentration c / c0: 1 at the separator side." if pen else
                                 "Concentration c / c_separator: 0 at the collector, 1 at the separator side.")
        sw, tl, tip = self._leg["Dead-end"]
        tl.setText("Out of reach" if pen else "Dead-end")
        t = ("Printed material where c / c0 is below 1/e: the electrolyte barely reaches it at this C-rate." if pen
             else tip)
        sw.setToolTip(t)
        tl.setToolTip(t)
        sw, tl, tip = self._leg["Flow lines"]
        t = ("Each line carries the same share of the flux entering at the top and ends where the material has taken "
             "it down to 1/e of the mean." if pen else tip)
        sw.setToolTip(t)
        tl.setToolTip(t)

    def _rate_picked(self) -> None:
        self._want_rate = self.c_rate()                  # 1.9: the view keeps the user's pick (a project)
        if self.mode() == MODE_PEN:
            self._pen_timer.start()

    def _pen_param_edited(self, item) -> None:
        """An edit in the battery check's parameter table: D0, c0 or the electrolyte model change the mode's result."""
        key = item.data(Qt.ItemDataRole.UserRole)
        if key in ("d0_panel", "c_e0", "electrolyte") and self.mode() == MODE_PEN:
            self._pen_timer.start()

    def _start_pen(self) -> None:
        if self.cut is None or self.mode() != MODE_PEN:
            return
        c = self.c_rate()
        if c is None:
            return
        try:
            p = self._pen_params()
        except (ValueError, KeyError, TypeError) as exc:
            self._failed("penetration", exc)
            return
        self.map_status.setText("Solving the penetration…")
        self.bg.submit("pen", compute_pen, self.cut, c, p, on_done=self._on_pen,
                       on_error=lambda e: self._failed("penetration", e))

    def _on_pen(self, res: dict) -> None:
        self.pen = res
        if self.mode() != MODE_PEN:
            return
        self._draw_map()
        self._pen_tiles(res)
        self._draw_height()
        self._show_out_legend(bool(np.any(np.asarray(res["phase"]) == EDF.OUTSIDE)))   # 1.9: as the tortuosity map
        coarse = " · coarse pixels" if res.get("coarse") else ""
        self.map_status.setText(f"{c_rate_text(res['c_rate'])} · S0 {res['S0']:.2f} mol m⁻³ s⁻¹ · "
                                f"{res['phase'].shape[1]} × {res['phase'].shape[0]} pixels{coarse} · "
                                f"{res['seconds']:.1f} s")
        self.map_status.setToolTip(
            "S0 = C c_max f_AM (1 − ε_wall) / 3600: what the printed material takes per second and volume at c0. "
            f"D0 {res['params']['d0']:.2g} m² s⁻¹ and c0 {res['params']['c0']:g} mol m⁻³ from the battery check's "
            f"parameters; c_max and f_AM from the {res['params'].get('material', 'LFP')} set.")
        self._fill_math()
        self.computed.emit("pen")

    def _pen_tiles(self, res: dict) -> None:
        from ..battery.model import CRIT_TARGET
        d = res.get("depth_um")
        lam, lam0 = res["lambda_um"], res["lambda0_um"]
        self.t_tau.set("Penetration", "Full depth" if d is None else f"{d:,.0f} µm",
                       "Depth below the separator side where the electrolyte's mean c / c0 falls to 1/e. Full depth: "
                       "it stays above that down to the collector.")
        u = res["util"]
        self.t_eps.set("Utilisation", f"{u * 100:.0f} %" if math.isfinite(u) else "—",
                       "Share of the printed material's capacity reached at this C-rate: the mean of c / c0 over the "
                       "material on this cut (first-order uptake).",
                       status="warn" if math.isfinite(u) and u < CRIT_TARGET else None)
        self.t_deff.set("Decay length", f"{lam:,.0f} µm",
                        f"λ = √(D0 ε_wall^α c0 / S0) inside a printed line; {lam0:,.0f} µm in free electrolyte. A deep "
                        "uniform slab's penetration depth.")
        n = int(res.get("n_wall") or 0)
        share = float(np.count_nonzero(res["dead"])) / n if n else 0.0
        self.t_dead.set("Out of reach", f"{share * 100:.1f} %",
                        "Share of the printed material on this cut where c / c0 is below 1/e.")

    def _follow_map_y(self, _vb=None, _rng=None) -> None:
        """The per-height plot keeps the map's heights (the same range on views of the same height)."""
        y0, y1 = self.map_plot.getViewBox().viewRange()[1]
        self.height_plot.setYRange(y0, y1, padding=0.0)

    def _draw_height(self) -> None:
        hp = self.height_plot
        hp.clear()
        res = self.pen
        if res is None:
            return
        p = T.palette(self.theme)
        z = np.asarray(res["z_um"], dtype=float)
        hp.plot(np.asarray(res["c_z"], dtype=float) * 100.0, z, connect="finite",
                pen=pg.mkPen(p["text_muted"], width=1.5, style=Qt.PenStyle.DashLine))
        hp.plot(np.asarray(res["util_z"], dtype=float) * 100.0, z, connect="finite",
                pen=pg.mkPen(p["accent_text"], width=2))
        if res.get("depth_um") is not None:
            hp.addItem(pg.InfiniteLine(pos=float(res["height_um"]) - float(res["depth_um"]), angle=0, movable=False,
                                       pen=pg.mkPen(p["text_muted"], width=1, style=Qt.PenStyle.DotLine)))
        hp.setXRange(0.0, 100.0, padding=0.02)
        self._follow_map_y()

    # ------------------------------------------------------------------ 1.9 (E1): the cut's plane in 3D
    def _build_plane_inset(self) -> None:
        """The inset beside the map (`echem_inset.PlaneInset`): the whole part (an STL design's mesh as sliced, else
        the plan's printed layers) with the map's cut as a translucent plane.  The plane moves with the Cut buttons and
        the slider at once (no solve waited for); the part is drawn in the worker once per design ("inset")."""
        self._part_mesh: Optional[tuple] = None            # (design, mesh) of `set_part_mesh`
        self._inset_for: Optional[tuple] = None            # (design, mesh) the inset's part was drawn for
        self._inset_job_for: Optional[tuple] = None        # (design, mesh) of the drawing in the worker
        self.inset = EI.PlaneInset(gl=self.gl_ok(), theme=self.theme)
        self.map_row.addWidget(self.inset, 0)                  # the map, the use per height (penetration), the inset
        self.axis.changed.connect(lambda _k: self._pos_text())      # the label and the plane follow the axis too
        self.map_stack.currentChanged.connect(self._inset_follow_map)
        self.computed.connect(self._inset_on_computed)
        self._inset_follow_map(self.map_stack.currentIndex())

    def set_part_mesh(self, mesh: Any, design: Any = None) -> None:
        """1.9 (E1): the model an STL design was sliced from (the build view's ghost), for the inset of `design` (None =
        the design on screen now); another design never uses it.  None: the inset draws the plan's printed layers."""
        d = self.design if design is None else design
        self._part_mesh = (d, mesh) if mesh is not None else None
        if self.layers is not None and d is self.design:
            self._start_inset()

    def _part_mesh_now(self) -> Any:
        pm = self._part_mesh
        return pm[1] if pm is not None and pm[0] is self.design else None

    def _inset_follow_map(self, index: int) -> None:
        self.inset.setVisible(index == 0)

    def _inset_on_computed(self, what: str) -> None:
        if what == "prep":
            self._start_inset()

    def _start_inset(self) -> None:
        if self.design is None or not self.layers or self.layers.get("footprint") is None:
            return
        want = (self.design, self._part_mesh_now())
        if self.inset.data is not None and self._inset_for is not None and \
                self._inset_for[0] is want[0] and self._inset_for[1] is want[1]:
            self._update_plane()
            return
        if self._inset_job_for is not None and self._inset_job_for[0] is want[0] and \
                self._inset_job_for[1] is want[1] and self.bg.busy("inset"):
            return
        self._inset_job_for = want
        self.inset.set_message("Drawing the part…")
        self.bg.submit_job("inset", EI.part_inset, want[0], self.layers, want[1],
                           on_done=lambda d, w=want: self._on_inset(d, w), on_error=self._inset_failed)

    def _on_inset(self, data: Any, want: tuple) -> None:
        if want[0] is not self.design or want[1] is not self._part_mesh_now():
            return                                                # drawn for a design no longer on screen
        self._inset_for = want
        self.inset.set_part(data)
        self._update_plane()
        self.computed.emit("inset")

    def _inset_failed(self, exc: BaseException) -> None:
        from .buildup_solid import SolidCancelled
        from .tasks import JobCancelled
        if isinstance(exc, (JobCancelled, SolidCancelled)):
            return
        log.debug("echem inset failed", exc_info=exc)
        self.inset.set_message(f"The part could not be drawn: {exc}"[:100])

    def _update_plane(self) -> None:
        """The inset's plane at the map's axis and slider (the position the label reads)."""
        inset = getattr(self, "inset", None)
        if inset is None:
            return
        lay = self.layers
        if not lay or lay.get("footprint") is None:
            inset.set_plane(None)
            return
        frac = self.pos.value() / self.pos.maximum()
        top = float(inset.data.hi[2]) if inset.data is not None else None
        try:
            plane = EI.plane_quad(lay, self.axis.current(), frac, z_top_um=top)
        except Exception:                                        # noqa: BLE001 - no plane, the map still works
            plane = None
        inset.set_plane(plane)

    # ------------------------------------------------------------------ math
    def _fill_math(self) -> None:
        clear_layout(self.math_grid)
        if self.info is None:
            self._math_rows = []
            self.math_grid.addWidget(label("The equations appear with a design.", "muted"), 0, 0, 1, 2)
            return
        info = dict(self.info, c_rates=tuple(self._rates))                  # 1.9 (E5): typed rates
        d0 = self._d0()
        if d0 is not None:                       # 1.9: the battery check's "Electrolyte D0 for H*", edits included
            info["D0"] = d0
        rows = EM.lines(info, self.cut, self.cell, pen=self.pen if self.mode() == MODE_PEN else None)
        self._math_rows = rows
        for i, r in enumerate(rows):
            k = label(r["label"], "muted")
            k.setToolTip(r["tip"])
            vv = _rich(r["html"])
            vv.setToolTip(r["tip"])
            self.math_grid.addWidget(k, i, 0, Qt.AlignmentFlag.AlignTop)
            self.math_grid.addWidget(vv, i, 1)

    def _d0(self) -> Optional[float]:
        """The electrolyte D0 of the H* rows: the battery check's "Electrolyte D0 for H*" (its default, or the value
        typed in its parameter table) — the same one the battery check's H* and the penetration mode use."""
        from ..battery import params as BPm
        try:
            v = BPm.values(self.battery._overrides).get("d0_panel")
            return float(v) if v is not None else None
        except (TypeError, ValueError, KeyError):
            return None

    # ------------------------------------------------------------------ battery
    def _battery_source(self) -> str:
        if self._battery_override is not None:
            return "card"
        if self.info is None:
            return "none"
        return "table" if self.info.get("battery_design") else "cut"

    def _battery_from_info(self) -> None:
        if self._pending is not None:                    # 1.4: the battery check waits for the lattice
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
            self.battery.status.setText(NEEDS_DESIGN)          # 1.4: the step that comes first
            return
        tiers, how = ED.battery_tiers(self.info, self.cut, self.profile)
        note = {"table": "Transport per tier from the TauFactor table + the walls' pores.",
                "cut": "Transport from the diffusion map's cut (walls included).",
                "bruggeman": "Bruggeman ε^1.5 until the diffusion map is computed."}.get(how, "")
        self.battery.set_tiers(tiers, self.profile, note)
        self._fill_loading()                              # 1.9 (E5): the model's loading of these tiers

    def shutdown(self) -> None:
        """The page's teardown (its window's close, or the application's quit): the pools stop, the cut timer stops,
        then the plots are closed while their scenes live (`view2d.close_plots`). Safe to call twice."""
        from shiboken6 import isValid
        if not isValid(self):
            return
        if not self.bg._closed:
            self.bg.shutdown()
        self._cut_timer.stop()
        self._eps_timer.stop()
        if self.battery._job is not None and self.battery._job.running:
            self.battery._job.cancel()
        from .view2d import close_plots
        close_plots(self)
