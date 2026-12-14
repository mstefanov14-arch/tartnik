"""
ajslice.gui.navigator — the layer navigator under the views (v0.8).

* `StatusStrip` — a custom-painted bar, one cell per layer, binned to its width (a bin shows its WORST layer,
  `preview.frames.strip_bins`, so a single failing layer is never binned away): ok muted green, WARN gold with dots,
  FAIL red with a hatch (never colour alone), grey where no status was reported; the layer on screen marked.  Click /
  drag jumps; the tooltip names the bin ("k 120–184 · ✕ FAIL · SUPPORT") and the failure range under it.
* `Navigator` — previous / next failure (from the failure ranges), Play / Pause (a layer every 0.15 s; on plans of more
  than 400 layers every s-th layer — the button says which), the layer slider (aligned with the strip), the exact
  layer box and the read-out "Layer k / n · z = … µm · ✕ FAIL · codes".
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

from . import tokens as T
from . import viewdata as VD
from .icons import icon

HANDLE_HALF = 7          # half the slider handle (style.py: 14 px) — the strip's cells line up with the slider's travel



def WARN_ON_LIGHT(pal: dict) -> str:
    """v1.6: the WARN cells of the strip on a light surface — the amber fill measured 1.5–1.8 : 1 on
    the light surfaces (docs/ui_contrast_check.py; an indicator needs 3 : 1), so a darker shade of the same amber,
    3.4 : 1 on surface_3 (ours)."""
    return VD.mix(pal["warn"], "#000000", 0.35)

class StatusStrip(QtWidgets.QWidget):
    """One cell per layer (binned to the width), click / drag = go to that layer."""

    layerPicked = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wsStrip")
        self.setMouseTracking(True)
        self.setMinimumHeight(T.SIZE["strip_h"] + 4)
        self.setMaximumHeight(T.SIZE["strip_h"] + 4)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pd: Optional[VD.PlanData] = None
        self.k = 0
        self.pal = T.palette(T.DEFAULT_THEME)
        self.theme = T.DEFAULT_THEME
        self._light = T.DEFAULT_THEME == "light"
        self._cache = None
        self._drag = False

    def set_plan(self, pd: Optional[VD.PlanData]):
        self.pd = pd
        self._cache = None
        self.update()

    def set_layer(self, k: int):
        self.k = int(k)
        self.update()

    def set_theme(self, theme: str):
        self.pal = T.palette(theme)
        self.theme = theme
        self._light = theme == "light"
        self._cache = None
        self.update()

    def ink_cells(self, w: int) -> list[tuple[int, int, str]]:
        """1.9 (C2 / C3): the ink of each stretch of the track (x0, x1, colour), for a plan of several inks; [] for
        a single-ink plan (the strip as before)."""
        pd = self.pd
        ink = getattr(pd, "ink", None) if pd is not None else None
        if ink is None or not pd.n or w <= 0:
            return []
        colors = VD.view_colors(self.theme)
        out = []
        for r in ink.runs:
            if r.n <= 0:
                continue
            x0 = int(round(r.k0 / pd.n * w))
            x1 = max(x0 + 1, int(round(r.k1 / pd.n * w)))
            out.append((x0, x1, ink.palette(colors)[r.slot]))
        return out

    # geometry ---------------------------------------------------------------
    def track(self) -> QRectF:
        return QRectF(HANDLE_HALF, 2, max(1.0, self.width() - 2 * HANDLE_HALF), self.height() - 4)

    def layer_at(self, x: float) -> int:
        if self.pd is None or self.pd.n == 0:
            return 0
        r = self.track()
        t = (x - r.left()) / r.width()
        return self.pd.clamp(int(np.floor(t * self.pd.n)))

    def bin_range(self, x: float) -> tuple[int, int]:
        """The layers of the bin under x (inclusive)."""
        pd = self.pd
        r = self.track()
        nb = max(1, min(int(r.width()), pd.n))
        i = int(np.clip(np.floor((x - r.left()) / r.width() * nb), 0, nb - 1))
        k0 = (i * pd.n) // nb
        k1 = ((i + 1) * pd.n) // nb - 1
        return k0, max(k0, k1)

    # paint ------------------------------------------------------------------
    def _image(self) -> QtGui.QImage:
        """The cells as an image the width of the track (rebuilt when the plan, theme or width changes)."""
        r = self.track()
        w, h = max(1, int(r.width())), max(1, int(r.height()))
        key = (w, h, id(self.pd), self.pal["ok"], self._light, id(getattr(self.pd, "ink", None)))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QtGui.QColor(self.pal["surface_3"][:7]))
        pd = self.pd
        if pd is not None and pd.n:
            bins, starts = pd.strip_bins(w)
            nb = len(bins)
            col = {-1: QtGui.QColor(self.pal["surface_4"][:7]),
                   0: QtGui.QColor(VD.mix(self.pal["ok"], self.pal["surface_2"], 0.55)),
                   1: QtGui.QColor(WARN_ON_LIGHT(self.pal) if self._light else self.pal["warn"][:7]),
                   2: QtGui.QColor(self.pal["fail"][:7])}
            dark = QtGui.QColor(VD.mix(self.pal["fail"], "#000000", 0.45))
            dot = QtGui.QColor(VD.mix(self.pal["warn"], "#000000", 0.45))
            p = QtGui.QPainter(img)
            for i in range(nb):
                x0 = int(round(i * w / nb))
                x1 = int(round((i + 1) * w / nb))
                if x1 <= x0:
                    x1 = x0 + 1
                rr = int(bins[i])
                p.fillRect(QtCore.QRect(x0, 0, x1 - x0, h), col.get(rr, col[-1]))
            # patterns: FAIL hatched, WARN dotted (the status is never colour alone)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
            for i in range(nb):
                rr = int(bins[i])
                if rr < 1:
                    continue
                x0 = int(round(i * w / nb))
                x1 = max(x0 + 1, int(round((i + 1) * w / nb)))
                p.save()
                p.setClipRect(QtCore.QRect(x0, 0, x1 - x0, h))
                if rr == 2:
                    p.setPen(QtGui.QPen(dark, 1))
                    for xx in range(x0 - h - (x0 % 4), x1 + h, 4):
                        p.drawLine(xx, h, xx + h, 0)
                else:
                    p.setPen(QtGui.QPen(dot, 1))
                    for xx in range(x0 - (x0 % 4) + 1, x1, 4):
                        for yy in range(2, h - 1, 4):
                            p.drawPoint(xx + ((yy // 4) % 2) * 2, yy)
                p.restore()
            # 1.9 (C2 / C3): a plan of several inks — the top of the strip in the colour of the ink of each run
            band = max(3, h // 3)
            for (x0, x1, col) in self.ink_cells(w):
                p.fillRect(QtCore.QRect(x0, 0, x1 - x0, band), QtGui.QColor(col))
            p.end()
        self._cache = (key, img)
        return img

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        r = self.track()
        img = self._image()
        path = QtGui.QPainterPath()
        path.addRoundedRect(r, 2, 2)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        p.setClipPath(path)
        p.drawImage(r.topLeft(), img)
        p.setClipping(False)
        p.setPen(QtGui.QPen(QtGui.QColor(self.pal["border"][:7]), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 2, 2)
        pd = self.pd
        if pd is not None and pd.n:
            x = r.left() + (self.k + 0.5) / pd.n * r.width()
            p.setPen(QtGui.QPen(QtGui.QColor(self.pal["viewport_bottom"][:7]), 4))
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
            p.setPen(QtGui.QPen(QtGui.QColor(self.pal["layer_current"][:7]), 2))
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    # mouse ------------------------------------------------------------------
    def mousePressEvent(self, ev):
        if self.pd is None or self.pd.n == 0 or ev.button() != Qt.MouseButton.LeftButton:
            return
        self._drag = True
        self.layerPicked.emit(self.layer_at(ev.position().x()))
        ev.accept()

    def mouseMoveEvent(self, ev):
        if self.pd is None or self.pd.n == 0:
            return
        x = ev.position().x()
        if self._drag and ev.buttons() & Qt.MouseButton.LeftButton:
            self.layerPicked.emit(self.layer_at(x))
        k0, k1 = self.bin_range(x)
        txt = self.pd.bin_text(k0, k1)
        rng = self.pd.range_at(self.layer_at(x))
        if rng is not None and (int(rng.k0), int(rng.k1)) != (k0, k1):
            txt += (f"\nfailure range: layers {int(rng.k0):,}–{int(rng.k1):,} ({int(rng.k1) - int(rng.k0) + 1:,} layers)")
        QtWidgets.QToolTip.showText(ev.globalPosition().toPoint(), txt, self)

    def mouseReleaseEvent(self, ev):
        self._drag = False

    def tooltip_at(self, x: float) -> str:
        k0, k1 = self.bin_range(x)
        return self.pd.bin_text(k0, k1)


class Navigator(QtWidgets.QFrame):
    """The navigator row under the views (hidden without a plan)."""

    layerRequested = QtCore.Signal(int)
    playToggled = QtCore.Signal(bool)
    watchToggled = QtCore.Signal(bool)          # v1.1 A4: ▶ Watch it print (the deposition, layer after layer)
    #: 1.9 (C3): the Split here menu is about to show for layer k — whoever offers Z splits fills it (int, QMenu)
    splitMenuRequested = QtCore.Signal(int, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wsNavigator")
        self.pd: Optional[VD.PlanData] = None
        self.k = 0
        self.theme = T.DEFAULT_THEME
        self.pal = T.palette(self.theme)
        self.playing = False
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(int(VD.PLAY_STEP_S * 1000))
        self.timer.timeout.connect(self._tick)

        def tool(name, tip):
            b = QtWidgets.QToolButton(self)
            b.setProperty("role", "tool")
            b.setToolTip(tip)
            b.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
            b.setAutoRaise(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b._icon_name = name
            return b

        self.prev_btn = tool("skip-back", "Previous failure — the first layer of the previous failure range (Shift+F)")
        self.play_btn = tool("play", "Play")
        self.play_btn.setCheckable(True)
        self.next_btn = tool("skip-forward", "Next failure — the first layer of the next failure range (F)")
        self.prev_btn.clicked.connect(self.prev_failure)
        self.next_btn.clicked.connect(self.next_failure)
        self.play_btn.toggled.connect(self.set_playing)
        # v1.1 A4 (the deposition animation, easy to find): ONE clearly labelled control,
        # in every view mode — the nozzle prints layer after layer from the current layer up the stack
        self.watch_btn = QtWidgets.QToolButton(self)
        self.watch_btn.setObjectName("wsWatch")
        self.watch_btn.setProperty("role", "watch")
        self.watch_btn.setCheckable(True)
        self.watch_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.watch_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.watch_btn.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
        self.watch_btn.setAccessibleName("Watch it print")
        self.watch_btn.toggled.connect(self.watchToggled)
        self.set_watching(False)

        self.strip = StatusStrip(self)
        self.strip.layerPicked.connect(self._picked)
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setObjectName("wsSlider")
        self.slider.setMinimum(0)
        self.slider.setPageStep(10)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.valueChanged.connect(self._slid)
        self.slider.setToolTip("Layer — drag, or ← / → (PgUp / PgDn ± 10, Home / End)")
        # 1.9 (C3): Split here — the layers above (or below) this one print with another ink, as a Z band
        self.split_menu = QtWidgets.QMenu(self)
        self.split_menu.aboutToShow.connect(lambda: self.splitMenuRequested.emit(int(self.k), self.split_menu))
        self.split_btn = QtWidgets.QToolButton(self)
        self.split_btn.setObjectName("wsSplit")
        self.split_btn.setProperty("role", "tool")
        self.split_btn.setText("Split here")
        self.split_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.split_btn.setIconSize(QtCore.QSize(T.SIZE["icon_toolbar"], T.SIZE["icon_toolbar"]))
        self.split_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.split_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.split_btn.setMenu(self.split_menu)
        self.split_btn.setAccessibleName("Split here")
        self.split_btn.setToolTip("Split here — the layers from this one up (or below it) print with another ink: a "
                                  "Z band, coloured in the views; the multi-material tool shows the same bands")
        self.split_btn.setVisible(False)
        self.slider.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.slider.customContextMenuRequested.connect(self._slider_menu)

        self.spin_label = QtWidgets.QLabel("Layer", self)
        self.spin_label.setProperty("role", "muted")
        self.spin = QtWidgets.QSpinBox(self)
        self.spin.setObjectName("wsLayerSpin")
        self.spin.setKeyboardTracking(False)
        # (NoButtons leaves a 1-px line edit under the application stylesheet — the arrows stay; reported to)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.spin.setToolTip("Go to a layer — type its number and press Enter")
        self.spin.valueChanged.connect(self._spun)
        self.of_label = QtWidgets.QLabel("/ 0", self)
        self.of_label.setProperty("role", "numeric")
        self.of_label.setObjectName("wsOf")
        self.readout = QtWidgets.QLabel(self)
        self.readout.setObjectName("wsNavReadout")
        self.readout.setTextFormat(Qt.TextFormat.RichText)
        self.counts = QtWidgets.QLabel(self)
        self.counts.setObjectName("wsCounts")
        self.counts.setTextFormat(Qt.TextFormat.RichText)
        self.overline = QtWidgets.QLabel("LAYERS", self)
        self.overline.setProperty("role", "overline")

        g = QtWidgets.QGridLayout(self)
        self.grid = g
        g.setContentsMargins(12, 6, 14, 8)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(2)
        btns = QtWidgets.QHBoxLayout()
        btns.setSpacing(2)
        for b in (self.prev_btn, self.play_btn, self.next_btn):
            btns.addWidget(b)
        btns.addSpacing(6)
        btns.addWidget(self.watch_btn)
        g.addWidget(self.overline, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        g.addLayout(btns, 1, 0)
        g.addWidget(self.strip, 0, 1)
        g.addWidget(self.slider, 1, 1)
        right = QtWidgets.QHBoxLayout()
        right.setSpacing(6)
        right.addWidget(self.spin_label)
        right.addWidget(self.spin)
        right.addWidget(self.of_label)
        top = QtWidgets.QHBoxLayout()               # the counts; 1.9 (C3): Split here on their right (the row of
        top.setSpacing(6)                           # the slider keeps its room)
        top.addWidget(self.counts, 0, Qt.AlignmentFlag.AlignVCenter)
        top.addStretch(1)
        top.addWidget(self.split_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        g.addLayout(top, 0, 2, 1, 2)
        g.addLayout(right, 1, 2)
        g.setColumnStretch(1, 1)
        self._narrow = None
        self._place_readout(False)
        self.set_theme(self.theme)

    NARROW_PX = 900

    def _place_readout(self, narrow: bool):
        """Wide: the read-out after the exact layer box; narrow: on a row of its own (the slider keeps its room)."""
        if narrow == self._narrow:
            return
        self._narrow = narrow
        self.grid.removeWidget(self.readout)
        if narrow:
            self.readout.setMinimumWidth(0)
            self.grid.addWidget(self.readout, 2, 1, 1, 3, Qt.AlignmentFlag.AlignLeft)
        else:
            self.readout.setMinimumWidth(320)
            self.grid.addWidget(self.readout, 1, 3)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._place_readout(self.width() < self.NARROW_PX)

    # ------------------------------------------------------------------ data
    def set_plan(self, pd: Optional[VD.PlanData]):
        self.set_playing(False)
        self.pd = pd
        n = pd.n if pd is not None else 0
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.slider.setMaximum(max(n - 1, 0))
        self.spin.setRange(0, max(n - 1, 0))
        fm = QtGui.QFontMetrics(T.qfont("numeric"))
        self.spin.setFixedWidth(fm.horizontalAdvance(f"{max(n - 1, 0)}0") + 40)
        for w in (self.slider, self.spin):
            w.blockSignals(False)
        self.of_label.setText(f"/ {max(n - 1, 0):,}")
        self.of_label.setToolTip(f"layers 0–{max(n - 1, 0):,} ({n:,} layers)")
        self.strip.set_plan(pd)
        # a plan with no layers (zero-height mesh): the navigator is shown but disabled, the read-out says why
        empty = pd is not None and n == 0
        for w in (self.slider, self.spin, self.strip, self.prev_btn, self.next_btn, self.play_btn, self.watch_btn):
            w.setEnabled(not empty)
        self._play_tip()
        self._counts()
        self.set_layer(0)

    def set_layer(self, k: int):
        self.k = int(k)
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.slider.setValue(self.k)
        self.spin.setValue(self.k)
        for w in (self.slider, self.spin):
            w.blockSignals(False)
        self.strip.set_layer(self.k)
        self._readout()
        self._buttons()

    def set_split_enabled(self, on: bool, tip: str = ""):
        """1.9 (C3): show the Split here button (a window that offers Z splits); `tip` = why it is greyed out."""
        self.split_btn.setVisible(bool(on) or bool(tip))
        self.split_btn.setEnabled(bool(on))
        if tip:
            self.split_btn.setToolTip(tip)
        elif on:
            self.split_btn.setToolTip("Split here — the layers from this one up (or below it) print with another ink: "
                                      "a Z band, coloured in the views; the multi-material tool shows the same bands")

    def split_offered(self) -> bool:
        return self.split_btn.isVisible() and self.split_btn.isEnabled()

    def _slider_menu(self, pos):
        """Right-click on the slider: the Split here menu, at the layer on screen."""
        if not self.split_offered():
            return
        self.split_menu.popup(self.slider.mapToGlobal(pos))

    def _picked(self, k: int):
        self.layerRequested.emit(int(k))

    def _slid(self, v: int):
        self.layerRequested.emit(int(v))

    def _spun(self, v: int):
        self.layerRequested.emit(int(v))

    # ------------------------------------------------------------- failures
    def prev_failure(self):
        if self.pd is None:
            return
        p, _ = self.pd.neighbour_failures(self.k)
        if p is not None:
            self.layerRequested.emit(int(p))

    def next_failure(self):
        if self.pd is None:
            return
        _, n = self.pd.neighbour_failures(self.k)
        if n is not None:
            self.layerRequested.emit(int(n))

    def _buttons(self):
        pd = self.pd
        if pd is None or pd.n == 0:
            for b in (self.prev_btn, self.next_btn, self.play_btn):
                b.setEnabled(False)
            return
        p, n = pd.neighbour_failures(self.k)
        self.prev_btn.setEnabled(p is not None)
        self.next_btn.setEnabled(n is not None)
        self.play_btn.setEnabled(pd.n > 1)

    # ----------------------------------------------------------------- watch (v1.1 A4)
    def set_watching(self, on: bool):
        """The Watch it print button's state (the workspace owns the playback)."""
        on = bool(on)
        if self.watch_btn.isChecked() != on:
            self.watch_btn.blockSignals(True)
            self.watch_btn.setChecked(on)
            self.watch_btn.blockSignals(False)
        self.watch_btn.setText("Stop watching" if on else "Watch it print")
        self.watch_btn.setToolTip(("Stop the print playback (Esc)" if on else
                                   "Watch it print — the nozzle prints this layer and every layer above it, in the "
                                   ".lsp order, at one constant speed; the 3D build-up grows with it (P)"))
        self._watch_icon()

    def _watch_icon(self):
        on = self.watch_btn.isChecked()
        # v1.6: outlined, so the state's one filled button (Optimize / Export) leads
        self.watch_btn.setIcon(icon("x" if on else "play", "text" if on else "accent_text", theme=self.theme))

    # ----------------------------------------------------------------- play
    def toggle_play(self):
        self.set_playing(not self.playing)

    def set_playing(self, on: bool):
        on = bool(on) and self.pd is not None and self.pd.n > 1
        if on == self.playing:
            if self.play_btn.isChecked() != on:
                self.play_btn.blockSignals(True)
                self.play_btn.setChecked(on)
                self.play_btn.blockSignals(False)
            return
        self.playing = on
        self.play_btn.blockSignals(True)
        self.play_btn.setChecked(on)
        self.play_btn.blockSignals(False)
        if on:
            if self.k >= self.pd.n - 1:             # at the end: play from the first layer again
                self.layerRequested.emit(0)
            self.timer.start()
        else:
            self.timer.stop()
        self._icons()
        self._play_tip()
        self._readout()
        self.playToggled.emit(on)

    def _tick(self):
        pd = self.pd
        if pd is None:
            self.set_playing(False)
            return
        s = pd.play_stride()
        nxt = self.k + s
        if nxt > pd.n - 1:
            if self.k < pd.n - 1:
                self.layerRequested.emit(pd.n - 1)
            self.set_playing(False)
            return
        self.layerRequested.emit(int(nxt))

    def _play_tip(self):
        pd = self.pd
        if pd is None:
            tip = "Play (Space)"
        else:
            s = pd.play_stride()
            step = "every layer" if s == 1 else f"every {s}th layer (sampled: {pd.n:,} layers)"
            tip = (("Pause" if self.playing else "Flip through the layers") + f" (Space) — {step}, one step every "
                   f"{VD.PLAY_STEP_S:g} s; both views follow. To watch the deposition, use Watch it print")
        self.play_btn.setToolTip(tip)

    # ----------------------------------------------------------------- text
    def _readout(self):
        pd = self.pd
        pal = self.pal
        if pd is None:
            self.readout.setText("")
            return
        if pd.n == 0:
            self.readout.setText(f"<span style='color:{pal['text_muted'][:7]}'>No layers — nothing to print</span>")
            self.readout.setToolTip("The plan has no layers (a zero-height model has none to slice).")
            return
        k = self.k
        z = pd.z_um(k)
        nd = 1 if pd.dz_um >= 0.5 else 2
        bits = [f"<span style='font-family:\"{T.FONT_MONO}\"; color:{pal['text'][:7]}'>z = {VD.fmt_num(z, nd)} µm</span>"]
        sev = pd.sev[k]
        words: list = []
        if sev in ("warn", "fail", "info"):
            sp = T.status_parts(sev)
            col = pal[{"warn": "warn_text", "fail": "fail_text"}.get(sev, "info_text")][:7]
            words = VD.code_words(pd.codes[k])                       # v1.6: words, not code names
            # v1.6: one line — the first kind, "+N" for the others (all of them: the Why and the tooltip)
            codes = words[0] + (f" +{len(words) - 1}" if len(words) > 1 else "") if words else ""
            bits.append(f"<span style='color:{col}; font-weight:600'>{sp['glyph']} {sp['word']}</span>"
                        + (f" <span style='color:{col}'>· {codes}</span>" if codes else ""))
        else:
            sp = T.status_parts("ok")
            bits.append(f"<span style='color:{pal['ok_text'][:7]}; font-weight:600'>{sp['glyph']} {sp['word']}</span>")
        ink = getattr(pd, "ink", None)
        if ink is not None:                         # 1.9 (C2 / C3): the ink that prints this layer
            r = ink.run_at(k)
            if r is not None:
                col = ink.color_at(k, VD.view_colors(self.theme)) or pal["text"][:7]
                bits.append(f"<span style='color:{col}; font-weight:600'>■</span> "
                            f"<span style='color:{pal['text'][:7]}'>ink {r.letter}</span>")
        if self.playing:
            s = pd.play_stride()
            bits.append(f"<span style='color:{pal['text_muted'][:7]}'>playing"
                        + (f" · every {s}th layer" if s > 1 else "") + "</span>")
        self.readout.setText(" &nbsp;·&nbsp; ".join(bits))
        self.readout.setToolTip(f"z of layer {k:,} ({pd.z_source()})" + (f"\n{', '.join(words)}" if words else "")
                                + (f"\n{ink.run_line(k)}\n{ink.order_line()}" if ink is not None else ""))

    def _counts(self):
        pd = self.pd
        pal = self.pal
        if pd is None:
            self.counts.setText("")
            return
        c = pd.counts()
        parts = []
        for sev in ("ok", "warn", "fail"):
            sp = T.status_parts(sev)
            col = pal[{"ok": "ok_text", "warn": "warn_text", "fail": "fail_text"}[sev]][:7]
            parts.append(f"<span style='color:{col}'>{sp['glyph']} {sp['word']} {c[sev]:,}</span>")
        self.counts.setText(" &nbsp; ".join(parts))
        self.counts.setToolTip(f"Layer status, all {pd.n:,} layers" + (
            " (a cell shows the worst of its layers)" if pd.n > max(1, self.strip.track().width()) else ""))

    # ---------------------------------------------------------------- theme
    def set_theme(self, theme: str):
        self.theme = theme
        self.pal = T.palette(theme)
        self.strip.set_theme(theme)
        self._icons()
        self._readout()
        self._counts()

    def _icons(self):
        for b in (self.prev_btn, self.next_btn):
            b.setIcon(icon(b._icon_name, "text_2", theme=self.theme))
        if hasattr(self, "split_btn"):
            self.split_btn.setIcon(icon("scissors", "text_2", theme=self.theme))
        self.play_btn.setIcon(icon("pause" if self.playing else "play", "text_2", theme=self.theme))
        if hasattr(self, "watch_btn"):
            self._watch_icon()


__all__ = ["StatusStrip", "Navigator"]
