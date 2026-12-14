"""
ajslice.gui.battery_panel — the *Run battery check* panel (v1.2): a widget the parent places under
*High surface area build* > Battery preset.

Shows, for the design set with `set_design` (see `battery.tiers.tiers_from_design`):
* the rate curve, utilization against C-rate (log axis);
* a table: C-rate | critical thickness at 80 % utilization | the instant estimate H* | utilization | energy;
* the per-tier bars (share of each tier's capacity used at the chosen rate; tier 1 = collector);
* the parameter table (every value with its source in the tooltip; double-click a value to edit it);
* the label "model, not calibrated to your ink".

The model runs in a worker process (`battery.worker`); the button turns into Cancel while it runs.  The formulas used
for the tiers are in the tooltip of the "How the tiers are computed" line.  Detail lives in tooltips, labels are short.
No file is written.  Every number is a model result (ours).

v1.3: the panel lives in the Echem tab (`echem_page`).  `set_tiers` takes tiers computed elsewhere (a design
with no table cell gets its transport from the diffusion map); `resultReady(result)` fires with every result; and
`ProfileView` animates the electrolyte concentration c_e(z, t) and the local state of charge through the thickness
over the discharge at a chosen C-rate (`battery.model` profiles).

1.9 (rows E5, E5b): a parent may set `inputs_provider` — a callable returning the run's inputs (``c_rates``, ``params``,
``chemistry``, ``runs``, ``line``); Run then takes them from it (the Echem tab's C-rates and parameter set) and a set
that may not run is refused with its line (`set_blocked` greys Run while it stands).  `paramEdited(key, value)` fires
after a valid edit in the parameter table; `mark_stale(text)` says the result shown is for earlier inputs.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QProgressBar,
                               QLabel, QSlider, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..battery import params as BP
from ..battery import tiers as BT
from ..battery import worker as BW
from . import style as S
from . import tokens as T
from .widgets import Button, label

FORMULA = ("Per tier: porosity = 1 - rho (1 - eps_wall).  Transport B = Dz(rho) + rho eps_wall^1.5, where Dz is the "
           "computed D_eff/D0 of the cell's channels through the thickness (lookup table, TauFactor on the voxelized "
           "cell) and rho eps_wall^1.5 is the electrolyte path inside the printed lines (upper bound).  Solid-phase "
           "transport is one value for the whole electrode.")


class BatteryPanel(QWidget):
    _progress = Signal(float, str)
    _finished = Signal(object)
    resultReady = Signal(object)            # v1.3: every result (the Echem tab's profile view)
    paramEdited = Signal(str, object)       # 1.9 (E5): a valid edit in the parameter table (key, value)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._design: Optional[dict] = None
        self._profile: Any = None
        self._job: Optional[BW.BatteryJob] = None
        self._overrides: dict[str, Any] = {}
        self.result: Optional[dict] = None
        self.inputs_provider = None             # 1.9 (E5): the parent's run inputs (C-rates, parameters, chemistry)
        self._blocked: Optional[str] = None     # 1.9 (E5b): why Run is greyed (a set that may not run)
        self._stale: Optional[str] = None       # 1.9 (E5): the result on screen is for earlier inputs
        self._progress.connect(self._on_progress)
        self._finished.connect(self._on_finished)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.btn = Button("Run battery check", "primary", tooltip="Models the design's tiers as an LFP half-cell "
                          "(PyBaMM DFN, Li metal, Celgard 25 µm) in a background process; about 3 s for the rate "
                          "curve, 30-60 s with the critical thickness.")
        self.btn.clicked.connect(self._toggle)
        self.chk_crit = QCheckBox("Critical thickness")
        self.chk_crit.setToolTip("Also find the thickness at 80 % utilization for every rate (bisection; slower).")
        self.chk_crit.setChecked(True)
        top.addWidget(self.btn)
        top.addWidget(self.chk_crit)
        top.addStretch(1)
        lay.addLayout(top)
        self.status = label("Needs a design first.", "caption", wrap=True)     # 1.4: the step first
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.hide()
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        self.notice = label("model, not calibrated to your ink", "caption")
        self.notice.setToolTip("PyBaMM DFN with Prada2013 LFP and a lithium-metal counter electrode.  Tier porosity and "
                               "transport are computed from your design; nothing is fitted to rate tests.")
        lay.addWidget(self.notice)

        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(180)
        self.plot.setLogMode(x=True, y=False)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.setLabel("bottom", "C-rate")
        self.plot.setLabel("left", "Utilization (%)")
        self.plot.setYRange(0, 105)
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        lay.addWidget(self.plot)

        self.table = self._table(["C-rate", "Crit. µm", "H* µm", "Used", "mWh cm⁻²"])
        self.table.setToolTip("Crit. = critical thickness: where utilization falls to 80 %, tier shares kept (model).  H*: the "
                              "instant estimate sqrt(D0 B 3600 / C), about +-30 %.")
        lay.addWidget(self.table)

        self.tier_plot = pg.PlotWidget()
        self.tier_plot.setMinimumHeight(110)
        self.tier_plot.setMaximumHeight(140)
        self.tier_plot.setLabel("left", "Tier used (%)")
        self.tier_plot.setYRange(0, 105)
        lay.addWidget(self.tier_plot)

        self.how = label("How the tiers are computed", "caption")
        self.how.setToolTip(FORMULA)
        lay.addWidget(self.how)
        self.ptable = self._table(["Parameter", "Value", "Unit"], editable_col=1)
        self.ptable.itemChanged.connect(self._edited)
        lay.addWidget(self.ptable)
        self._fill_params()
        self.retheme()

    # ------------------------------------------------------------------ helpers
    def _table(self, heads: list[str], editable_col: Optional[int] = None) -> QTableWidget:
        t = QTableWidget(0, len(heads))
        t.setHorizontalHeaderLabels(heads)
        t.verticalHeader().hide()
        t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        t.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked if editable_col is not None
                          else QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return t

    @staticmethod
    def _fit(t: QTableWidget) -> None:
        t.resizeRowsToContents()
        h = t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(t.rowCount())) + 4
        t.setFixedHeight(h)

    def _pal(self) -> dict:
        t = getattr(self, "_theme", None)
        return T.palette(t) if t else S.pal()

    def retheme(self, theme: Optional[str] = None) -> None:
        if theme:
            self._theme = theme
        p = self._pal()
        for w in (self.plot, self.tier_plot):
            w.setBackground(p["surface_1"])
            for ax in ("left", "bottom"):
                a = w.getAxis(ax)
                a.setPen(p["text_muted"])
                a.setTextPen(p["text_muted"])
        if self.result is not None and theme:
            self.set_result(self.result, emit=False)

    def _fill_params(self) -> None:
        self.ptable.blockSignals(True)
        vals = BP.values(self._overrides)
        rows = BP.as_table(vals)
        self.ptable.setRowCount(len(rows))
        for i, r in enumerate(rows):
            a = QTableWidgetItem(r["label"])
            a.setFlags(Qt.ItemFlag.ItemIsEnabled)
            a.setToolTip(f"{r['source']}\n{r['tip']}".strip())
            v = QTableWidgetItem(f"{r['value']:g}" if isinstance(r["value"], (int, float)) else str(r["value"]))
            v.setData(Qt.ItemDataRole.UserRole, r["key"])
            v.setToolTip(a.toolTip())
            u = QTableWidgetItem(r["unit"])
            u.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for c, it in enumerate((a, v, u)):
                self.ptable.setItem(i, c, it)
        self.ptable.blockSignals(False)
        self._fit(self.ptable)

    def _edited(self, item: QTableWidgetItem) -> None:
        key = item.data(Qt.ItemDataRole.UserRole)
        if not key:
            return
        p = BP.default_params()[key]
        try:
            val = item.text().strip() if p.choices else float(item.text())
            if p.choices and val not in p.choices:
                raise ValueError
        except ValueError:
            self._fill_params()
            return
        self._overrides[key] = val
        if key == "eps_wall" and self._design is not None:
            self.set_design(self._design, self._profile)
        self.paramEdited.emit(key, val)         # 1.9 (E5): the Echem tab follows (its wall porosity, the project)

    # ------------------------------------------------------------------ design and run
    def set_design(self, design: dict, profile: Any = None) -> list[dict]:
        """Take the design (see `battery.tiers`); returns its tiers.  A bad design is said in the status line."""
        self._design, self._profile = design, profile
        try:
            self.tiers = BT.tiers_from_design(design, profile, float(BP.values(self._overrides)["eps_wall"]))
        except Exception as exc:
            self.tiers = []
            self.status.setText(f"This design cannot be read: {exc}")
            self.btn.setEnabled(False)
            return []
        self.btn.setEnabled(self._blocked is None)
        self.status.setText(self._ready_text())
        return self.tiers

    def set_tiers(self, tiers: list[dict], profile: Any = None, note: str = "") -> list[dict]:
        """v1.3: tiers computed elsewhere (`battery.tiers` format: thickness_um, porosity, B, …) — a design
        with no table cell, its transport from the diffusion map.  `note` goes in the status tooltip."""
        self._design, self._profile = None, profile
        self.tiers = [dict(t) for t in (tiers or [])]
        ok = bool(self.tiers) and all(t.get("thickness_um") and t.get("porosity") and t.get("B") for t in self.tiers)
        self.btn.setEnabled(ok and self._blocked is None)
        if not ok:
            self.tiers = []
            self.status.setText("This design has no tiers to model.")
            return []
        self.status.setText(self._ready_text())
        self.status.setToolTip(note)
        return self.tiers

    def _ready_text(self) -> str:
        """1.9: the status line with tiers set — why Run is greyed, else that the result shown is earlier, else the
        tiers."""
        if self._blocked:
            return self._blocked
        if self._stale and self.result is not None:
            return self._stale
        return "Ready: " + ", ".join(f"tier {t['index']} porosity {t['porosity']:.2f}, B {t['B']:.2f}"
                                     for t in getattr(self, "tiers", None) or [])

    def set_blocked(self, line: Optional[str]) -> None:
        """1.9 (E5b): grey Run with `line` (a parameter set that may not run), or None to allow it again."""
        was = self._blocked
        self._blocked = str(line) if line else None
        if self._job is not None and self._job.running:
            return
        has = bool(getattr(self, "tiers", None))
        self.btn.setEnabled(has and self._blocked is None)
        if self._blocked or (was and has):
            self.status.setText(self._ready_text())

    def mark_stale(self, text: str) -> None:
        """1.9 (E5): the result on screen is for earlier inputs (one line in the status; the next run replaces it)."""
        self._stale = str(text) if text else None
        if self.result is not None and not (self._job is not None and self._job.running) and not self._blocked:
            self.status.setText(text)

    def _toggle(self) -> None:
        if self._job is not None and self._job.running:
            self._job.cancel()
            return
        if not getattr(self, "tiers", None):
            return
        inp = self.inputs_provider() if callable(self.inputs_provider) else None      # 1.9 (E5): the tab's inputs
        if inp is not None and not inp.get("runs", True):
            self.status.setText(self._blocked or inp.get("line") or "This parameter set may not run.")
            return
        params = dict(inp["params"]) if inp is not None else dict(self._overrides)
        from ..battery.chemistry import Unrunnable
        try:
            self._job = BW.start(self.tiers, params, c_rates=(inp or {}).get("c_rates"),
                                 chemistry=(inp or {}).get("chemistry"), find_critical=self.chk_crit.isChecked(),
                                 on_progress=lambda f, t: self._progress.emit(f, t),
                                 on_done=lambda j: self._finished.emit(j))
        except Unrunnable as exc:
            self.status.setText(str(exc))
            return
        self.btn.setText("Cancel")
        self.bar.setValue(0)
        self.bar.show()
        self.status.setText("Starting the battery model")

    def _on_progress(self, frac: float, text: str) -> None:
        self.bar.setValue(int(frac * 1000))
        self.status.setText(text)

    def _on_finished(self, job: BW.BatteryJob) -> None:
        self.btn.setText("Run battery check")
        self.bar.hide()
        if job.status == "done":
            self.set_result(job.result)
        elif job.status == "cancelled":
            self.status.setText("Cancelled.")
        else:
            self.status.setText(job.error or "The battery model failed.")

    # ------------------------------------------------------------------ result
    def set_result(self, res: dict, emit: bool = True) -> None:
        self.result = res
        if emit:
            self._stale = None                  # 1.9 (E5): a new result is for the inputs on screen
        p = self._pal()
        C = res["c_rates"]
        u = [100 * x for x in res["utilization"]]
        self.plot.clear()
        self.plot.plot(C, u, pen=pg.mkPen(p["accent_text"], width=2), symbol="o", symbolSize=7,
                       symbolBrush=p["accent_text"], symbolPen=p["accent_text"])
        self.plot.getAxis("bottom").setTicks([[(np.log10(c), f"{c:g}") for c in C]])
        self.plot.addLine(y=80, pen=pg.mkPen(p["text_muted"], style=Qt.PenStyle.DashLine))
        crit = res.get("critical")
        self.table.setRowCount(len(C))
        for i, c in enumerate(C):
            ct = "-"
            if crit:
                ct = f"{crit['thickness_um'][i]:.0f}" + (f" ({crit['flags'][i]})" if crit["flags"][i] else "")
            row = [f"{c:g}C", ct, f"{res['hstar_um'][i]:.0f}", f"{u[i]:.0f} %", f"{res['energy_mWh_cm2'][i]:.2f}"]
            for j, t in enumerate(row):
                it = QTableWidgetItem(t)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.table.setItem(i, j, it)
        self._fit(self.table)
        use = res["tier_use"]
        self.tier_plot.clear()
        n = len(use["use"])
        self.tier_plot.addItem(pg.BarGraphItem(x=list(range(1, n + 1)), height=[100 * x for x in use["use"]], width=0.6,
                                               brush=p["accent"]))
        self.tier_plot.getAxis("bottom").setTicks([[(i + 1, f"tier {i + 1}") for i in range(n)]])
        self.tier_plot.setLabel("left", "Used (%)")
        self.tier_plot.setTitle(f"Share of each tier used at {use['c_rate']:g}C (tier 1 = collector)", size="9pt")
        self.status.setText(f"Done in {res['runtime_s']:.1f} s. {res['thickness_um']:.0f} µm, "
                            f"{res['theoretical_mAh_cm2']:.2f} mAh cm⁻² theoretical (model).")
        if emit:
            self.resultReady.emit(res)


# --------------------------------------------------------------------------- #
# v1.3: the animated profile through the thickness
# --------------------------------------------------------------------------- #
DEPLETED = 0.05            # c_e below this share of its start value counts as depleted (shown as a band; ours)
FRAME_MS = 70              # one animation frame (80 frames ≈ 6 s)
#: 1.9 (E4): the through-thickness plots — their axis titles, each plot's height and the left axes' common width
#: (px; the two plots share the horizontal axis, so their left axes are as wide as each other); display only, ours
#: [ASSUMED]
THICKNESS_TITLE = "Thickness from the current collector (µm)"
CE_TITLE = "Electrolyte (× start)"
SOC_TITLE = "State of charge (0–1)"
PROFILE_PLOT_H = 220
PROFILE_AXIS_H = 36          # the lower plot's extra height: its thickness axis, values and title
PROFILE_AXIS_W = 64


def _rate_text(c: float) -> str:
    return {0.5: "C/2", 0.25: "C/4", 0.1: "C/10", 0.2: "C/5"}.get(float(c), f"{float(c):g}C")


def depleted_span(z: np.ndarray, rel: np.ndarray, limit: float = DEPLETED) -> Optional[tuple[float, float]]:
    """(z_low, z_high) µm of the cathode where c_e / c_e0 < `limit`, or None."""
    m = np.asarray(rel) < float(limit)
    if not m.any():
        return None
    zz = np.asarray(z)[m]
    return float(zz.min()), float(zz.max())


class ProfileView(QWidget):
    """c_e(z, t) / c_e0 and the local state of charge through the thickness over a discharge, one C-rate at a time,
    with a time slider and Play.  1.9 (E4): the thickness runs across, from the current collector (0, left) to the
    separator (the shaded band at the right of both plots); the concentration plot sits above the state-of-charge plot
    and they share that horizontal axis.  Where the electrolyte runs out (c_e < 5 % of its start) a band marks the
    depth the diffusion limit leaves unused.  (Before 1.9 the thickness ran up the vertical axis of two plots side by
    side.)"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._prof: dict = {}
        self._rate: Optional[float] = None
        self._i = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        row = QHBoxLayout()
        self.rate = QComboBox()
        self.rate.setToolTip("The C-rate whose discharge is shown (the rates of the run).")
        self.rate.currentIndexChanged.connect(self._rate_picked)
        self.play_btn = Button("Play", "secondary", icon_name="play", tooltip="Play the discharge from the start")
        self.play_btn.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setToolTip("Time through the discharge")
        self.slider.valueChanged.connect(self.set_frame)
        row.addWidget(self.rate)
        row.addWidget(self.play_btn)
        row.addWidget(self.slider, 1)
        lay.addLayout(row)
        self.readout = label("Run the battery check to see the profiles.", "caption")
        self.readout.setToolTip("Time since the discharge began · cell voltage · share of the electrode's capacity "
                                "delivered so far (model).")
        rrow = QHBoxLayout()
        rrow.addWidget(self.readout, 1)
        self.key_now, self.key_start = QLabel(), QLabel()      # the legend: two series in both plots
        for sw, text in ((self.key_now, "now"), (self.key_start, "start")):
            rrow.addWidget(sw)
            rrow.addWidget(label(text, "caption"))
        lay.addLayout(rrow)
        # 1.9 (E4): concentration above state of charge, the thickness across both (one shared horizontal axis)
        plots = QVBoxLayout()
        plots.setSpacing(2)
        self.ce_plot = pg.PlotWidget()
        self.soc_plot = pg.PlotWidget()
        for w, yl, h in ((self.ce_plot, CE_TITLE, PROFILE_PLOT_H),
                         (self.soc_plot, SOC_TITLE, PROFILE_PLOT_H + PROFILE_AXIS_H)):
            w.setFixedHeight(h)
            w.setLabel("left", yl)
            w.showGrid(x=True, y=True, alpha=0.15)
            w.getAxis("bottom").enableAutoSIPrefix(False)
            w.getAxis("left").enableAutoSIPrefix(False)
            w.getAxis("left").setWidth(PROFILE_AXIS_W)
            w.setMouseEnabled(x=False, y=False)
            w.hideButtons()
            plots.addWidget(w)
        self.soc_plot.setLabel("bottom", THICKNESS_TITLE)
        self.ce_plot.getAxis("bottom").setStyle(showValues=False)     # the plot below reads the thickness
        self.ce_plot.setToolTip("Electrolyte salt concentration through the thickness (collector at 0, left), as a "
                                "share of its value before the discharge. Dashed: the start.")
        self.soc_plot.setToolTip("Local state of charge of the LFP: 1 before the discharge, 0 where the particles are "
                                 "fully lithiated. Dashed: the start.")
        self.soc_plot.setXLink(self.ce_plot)
        lay.addLayout(plots)
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._tick)
        self._items: dict = {}
        self._theme: Optional[str] = None
        self.retheme()
        self._set_enabled(False)

    def _pal(self) -> dict:
        return T.palette(self._theme) if self._theme else S.pal()

    # ------------------------------------------------------------------ state
    def _set_enabled(self, on: bool) -> None:
        for w in (self.rate, self.play_btn, self.slider):
            w.setEnabled(bool(on))

    def rates(self) -> list[float]:
        return sorted(self._prof)

    def frames(self) -> int:
        p = self._prof.get(self._rate)
        return int(len(p["t_s"])) if p else 0

    def set_result(self, res: Optional[dict]) -> None:
        """Take a battery-check result (its ``profiles``: {C-rate: …}); shows 1C (or the nearest rate) at its start."""
        self.play(False)
        prof = {}
        for C, p in ((res or {}).get("profiles") or {}).items():
            if isinstance(p, dict) and not p.get("error") and len(p.get("t_s", [])):
                prof[float(C)] = p
        self._prof = prof
        self.rate.blockSignals(True)
        self.rate.clear()
        for C in self.rates():
            self.rate.addItem(_rate_text(C), C)
        self.rate.blockSignals(False)
        self._set_enabled(bool(prof))
        if not prof:
            self._rate = None
            self.readout.setText("No profiles in this result.")
            self._clear()
            return
        pick = min(self.rates(), key=lambda c: abs(np.log(c)))
        self.rate.setCurrentIndex(self.rates().index(pick))
        self.set_rate(pick)

    def set_rate(self, C: float) -> None:
        self._rate = float(C)
        n = self.frames()
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._draw_static()
        self.set_frame(0)

    def _rate_picked(self, i: int) -> None:
        C = self.rate.itemData(i)
        if C is not None:
            self.set_rate(float(C))

    def frame(self) -> int:
        return self._i

    def set_frame(self, i: int) -> None:
        p = self._prof.get(self._rate)
        if not p:
            return
        n = len(p["t_s"])
        i = int(min(max(0, int(i)), n - 1))
        self._i = i
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        z = np.asarray(p["z_um"])
        rel = np.asarray(p["c_e"][i]) / float(p["c_e0"])
        soc = np.asarray(p["soc"][i])
        zs = np.asarray(p["z_soc_um"])
        self._items["ce_now"].setData(z, rel)                   # 1.9 (E4): the thickness across
        self._items["soc_now"].setData(zs, soc)
        cath = np.asarray(p["region"]) == 0
        span = depleted_span(z[cath], rel[cath])
        reg = self._items["depleted"]
        reg.setVisible(span is not None)
        self._items["depleted_txt"].setVisible(span is not None)
        if span is not None:
            reg.setRegion(span)
            y1 = self.ce_plot.getViewBox().viewRange()[1][1]
            self._items["depleted_txt"].setPos(span[0], y1)
        t = float(p["t_s"][i])
        u = p.get("utilization")
        used = f" · {float(u[i]) * 100:.0f} % used" if u is not None else ""
        tt = f"{t:.1f} s" if t < 120.0 else f"{t / 60.0:.1f} min"
        self.readout.setText(f"t {tt} · {float(p['voltage'][i]):.2f} V{used} · {_rate_text(self._rate)}")

    def state(self) -> dict:
        """What is on screen (tests): rate, frame, frames, the depleted span (µm) and the readout."""
        p = self._prof.get(self._rate)
        span = None
        if p:
            z = np.asarray(p["z_um"])
            rel = np.asarray(p["c_e"][self._i]) / float(p["c_e0"])
            cath = np.asarray(p["region"]) == 0
            span = depleted_span(z[cath], rel[cath])
        return {"rate": self._rate, "frame": self._i, "frames": self.frames(), "depleted": span,
                "readout": self.readout.text(), "playing": self._timer.isActive()}

    # ------------------------------------------------------------------ animation
    def toggle_play(self) -> None:
        self.play(not self._timer.isActive())

    def play(self, on: bool) -> None:
        if on and self.frames() > 1:
            if self._i >= self.frames() - 1:
                self.set_frame(0)
            self._timer.start()
            self.play_btn.setText("Pause")
            self.play_btn.set_icon_name("pause")
        else:
            self._timer.stop()
            self.play_btn.setText("Play")
            self.play_btn.set_icon_name("play")

    def _tick(self) -> None:
        if self._i >= self.frames() - 1:
            self.play(False)
            return
        self.set_frame(self._i + 1)

    # ------------------------------------------------------------------ drawing
    def _clear(self) -> None:
        for w in (self.ce_plot, self.soc_plot):
            w.clear()
        self._items = {}

    def _draw_static(self) -> None:
        p = self._prof.get(self._rate)
        self._clear()
        if not p:
            return
        pal = self._pal()
        L, Ls = float(p["thickness_um"]), float(p["separator_um"])
        # 1.9 (E4): the thickness across — the separator is a band at the right of both plots
        bands = []
        for w in (self.ce_plot, self.soc_plot):
            band = pg.LinearRegionItem(values=(L, L + Ls), orientation="vertical", movable=False,
                                       brush=pg.mkBrush(pal["surface_4"]), pen=pg.mkPen(None))
            band.setZValue(-10)
            w.addItem(band)
            bands.append(band)
        sep = bands[0]
        cmax = float(np.nanmax(np.asarray(p["c_e"]))) / float(p["c_e0"])
        ce_top = max(1.05, cmax * 1.05)
        txt = pg.TextItem("separator", color=pal["text_muted"], anchor=(0, 0))
        self.ce_plot.addItem(txt)
        dep = pg.LinearRegionItem(values=(0, 0), orientation="vertical", movable=False,
                                  brush=pg.mkBrush(QColorA(pal["warn"], 60)), pen=pg.mkPen(None))
        dep.setZValue(-5)
        self.ce_plot.addItem(dep)
        dtxt = pg.TextItem("depleted", color=pal["warn_text"], anchor=(0, 0))
        self.ce_plot.addItem(dtxt)
        z = np.asarray(p["z_um"])
        rel0 = np.asarray(p["c_e"][0]) / float(p["c_e0"])
        zs = np.asarray(p["z_soc_um"])
        dash = pg.mkPen(pal["text_muted"], width=1, style=Qt.PenStyle.DashLine)
        now = pg.mkPen(pal["accent_text"], width=2)
        self.key_now.setPixmap(_line_pixmap(pal["accent_text"], 2, False))
        self.key_start.setPixmap(_line_pixmap(pal["text_muted"], 1, True))
        start_ce = self.ce_plot.plot(z, rel0, pen=dash)
        ce_now = self.ce_plot.plot(z, rel0, pen=now)
        self.soc_plot.plot(zs, np.asarray(p["soc"][0]), pen=dash)
        soc_now = self.soc_plot.plot(zs, np.asarray(p["soc"][0]), pen=now)
        self.ce_plot.setYRange(0.0, ce_top, padding=0)
        self.soc_plot.setYRange(0.0, 1.05, padding=0)
        self.ce_plot.setXRange(0.0, L + Ls, padding=0.01)
        txt.setPos(L, ce_top)
        self._items = {"ce_now": ce_now, "soc_now": soc_now, "start": start_ce, "depleted": dep,
                       "depleted_txt": dtxt, "separator": sep}

    def retheme(self, theme: Optional[str] = None) -> None:
        if theme:
            self._theme = theme
        pal = self._pal()
        for w in (self.ce_plot, self.soc_plot):
            w.setBackground(pal["surface_1"])
            for ax in ("left", "bottom"):
                a = w.getAxis(ax)
                a.setPen(pal["text_muted"])
                a.setTextPen(pal["text_muted"])
        if self._prof:
            i = self._i
            self._draw_static()
            self.set_frame(i)


def _line_pixmap(hex_: str, width: int, dashed: bool):
    """A short line swatch for the legend."""
    from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
    pm = QPixmap(22, 10)
    pm.fill(QColor(0, 0, 0, 0))
    qp = QPainter(pm)
    pen = QPen(QColor(hex_[:7]), width)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    qp.setPen(pen)
    qp.drawLine(1, 5, 21, 5)
    qp.end()
    return pm


def QColorA(hex_: str, alpha: int):
    """A QColor from '#RRGGBB' (or '#RRGGBBAA') with alpha 0–255."""
    from PySide6.QtGui import QColor
    c = QColor(hex_[:7])
    c.setAlpha(int(alpha))
    return c
