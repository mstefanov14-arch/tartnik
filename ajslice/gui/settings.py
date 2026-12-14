"""
ajslice.gui.settings — the settings panel (left): the Streamlit sidebar regrouped for an engineer (v0.8).

Groups: Machine & nozzle · Process (the three values you confirm first: droplet, layer height estimate, critical angle;
then min trace, clearance, scan speed, focus ratio, passes) · Rules & paths · Advanced (collapsed).  The profile the
pipeline receives is `H.build_profile(nozzle, values, confirmed=…)` exactly as the Streamlit app built it: the preset
table + the values you CHANGED (+ the three, when "These are my values" is ticked) in `user_supplied`.

Every preset-derived value shows its provenance pill (H.field_provenance / H.prov_tags; the source line in the
tooltip), a changed dot and Reset to the preset value.  The search field filters the rows.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLineEdit, QPlainTextEdit, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from ..services import helpers as H
from ..slicer import short_stroke as _SS
from . import adapters as A
from . import tokens as T
from .widgets import (Banner, CollapsibleSection, NumberField, ParamRow, SearchField, SegmentedControl, TagLabel,
                      label, must_read, set_prop)

SP = T.SPACE

# --------------------------------------------------------------------------- #
# the help texts (the Streamlit app's, same words; "sidebar" → "settings")
# --------------------------------------------------------------------------- #
HELP = {
    "nozzle": "Preset table: rows of ajslice/config/nozzles.json (or the file named by $AJSLICE_NOZZLES). A new system "
              "is a new row — no code change.",
    "arc_diameter_um": "Your value: the arc diameter — the circle the toolpath draws for one drop (an Arc of half this "
                  "radius) for THIS nozzle and ink. Always overrides the preset.",
    "line_width_um": "Bead width: the printed width of ONE continuous trace (walls, outlines, fills); one wall trace "
                     "makes a 50–60 µm wall. Pillar layers are discs of 2 × ArcR, not this width.",
    "scan_speed_mm_s": "Global per .prg in VMTools (the AJ300 as programmed); a speed ramp needs one file per band. "
                       "Every printer time the app shows uses this speed.",
    "focus_ratio": "Sheath / carrier flow ratio — compute it from your flows (aj_printing.md); written into headers.",
    "layer_height_um": "Your estimate of build height per layer. Drives lean angles and the band Z-raise schedule; every "
                       "header and run sheet labels it [ASSUMED].",
    "min_trace_um": "Narrowest continuous line; narrower slice contours are dropped and counted, never silently.",
    "passes": "Repeat copies of the whole geometry. For pads and wavy walls this is the Layers row on the shape card "
              "(Parametric) — the two always show the same number.",
    "critical_angle_deg": "From the substrate, 90° = vertical. Your value: columns leaning below it FAIL; up to 1 % of "
                          "the surface may sit below it.",
    "clearance_um": "Overspray clearance between separate features, edge to edge (default ~60 µm; "
                    "pillars at 36 µm centre spacing fused).",
    "pillar_max_diam_um": "Blank = 4 × arc diameter. Compact contours up to this diameter become one Arc per layer; larger "
                          "ones become outline + fill. As-printed pillars are Ø 128 µm — raise this if your pillars slice "
                          "as fills.",
    "leaning_clearance_um": "Minimum centre gap for leaning columns (angled sweeps used 300–500 µm).",
    "workers": "Blank = auto, min(4, CPUs − 1). Processes the pipeline uses for the per-layer stages (STL mode). The "
               "result is identical for any number; only the time changes.",
    # v1.6.0 (UI review UI-24): plain words, no layer name, flag or decision number
    "cal_box": "Adds the 10 mm calibration square, checked by eye after the print. Off by default. It prints, as one "
               "more feature in the .prg (the Export sheet counts it); its label does not print.",
    "reference_set": "Adds one small pillar and one wall beside the part in each file, to measure this print's growth "
                     "and bead width (STL slices and the pad, wavy wall and grid shapes). Off by default.",
    "square_fillets": "STL mode. On (default): a rounded or chamfered bottom / top edge of the STL (a 3D edge fillet, "
                      "up to 2 droplets tall [ASSUMED]) is printed as the sharp edge it rounds. At our scale an FDM "
                      "model's edge round shrinks to a few µm and the first layers come out smaller than the wall above "
                      "them — an overhang right at the substrate. 2D fillets (rounded vertical "
                      "corners) are left as designed either way. Off = slice the STL exactly as drawn.",
    "outline_only": "STL mode. On: every solid cross-section prints as its outline only — one closed trace around it "
                    "(and one around each hole), no infill: vase mode, for models drawn solid that should print as a "
                    "single wall (e.g. a solid 'vase-mode' bin with a wavy edge). Thin walls and pillars print as "
                    "before. Off (default): solid sections get outline + infill. The size suggestion and the "
                    "print-time estimate before slicing still assume infill; the result's print time is exact.",
    "thin_widen": "STL mode. On (default): a contour thinner than the min trace is printed as "
                  "ONE trace along its centreline — wider than designed, same layout, so a fine pattern keeps its "
                  "strokes and gaps (like an infill drawn in single traces) — and every gap of the pattern it narrows "
                  "is checked (GAP). Off: such contours are left out of the print, and each layer that loses one "
                  "says so with its width (SUBTRACE).",
    "short_strokes": (f"STL mode. On (default): one warning per run of layers where a line one trace wide, shorter "
                      f"than {_SS.SHORT_STROKE_BEAD_WIDTHS:g} bead widths, prints on {_SS.SHORT_STROKE_MIN_LAYERS} or "
                      "more layers in a row — it builds up as a cone, not a wall (est.; both limits assumed; a preset "
                      "fitted on the calibration coupon's short strokes uses its own measured number of bead widths, "
                      "and the warning says so). Off: no such warning, nothing else changes."),
    "growth_match": "STL mode. With a measured preset (300-NMC) pillars, walls "
                    "and fills build at different rates per pass (NMC: 3.59 / 2.74 / 1.35 µm); walls and fills get "
                    "extra passes (or pillars fewer drops) so every feature keeps up with the layer height. No effect "
                    "on presets without measured rates. Off: one pass per layer.",
    "print_order": "STL mode. Nearest: every "
                   "layer starts at the same corner and goes to the nearest feature next (every feature waits one "
                   "layer time). Chain: each layer starts where the last ended — least travel, but the last feature of "
                   "a layer is printed again first. Rows: pillars in row-major boustrophedon, then paths.",
    # one plain line each (no command line in the app); both off by default, not yet confirmed by a print
    "alternate_starts": "Every second layer prints each wall from its other end and each loop from its far side, so "
                        "the starts and stops do not pile up in one place (not yet checked by a print).",
    "lead_in": "Each closed loop starts a short way before its seam, on its own path, so that short stretch prints "
               "twice (not yet checked by a print).",
    "edge": "STL mode. Where a fill section's outline bead sits. "
            "Full coverage centres it on the design contour — the print is half a line width wider all "
            "round, holes and gaps one line width narrower. Inset centres it half a line width inside, so the bead's "
            "outer edge lands on the design contour — holes, gaps and outer dimensions keep their size. Auto "
            "(default) insets every body, as Inset does (since 1.6: the print's outer edge is the model's); Full "
            "coverage is the choice for a pad that wants it. Walls, rings and pillars are unchanged.",
    "growth_margin": "Leans are judged, and angles turned into steps, at a growth this share lower (0.10 = 10 %); "
                     "0 = none.",
    "shutter_cycle_s": "Time per printed feature beyond deposition and travel (shutter open / close and the move "
                       "overheads) — a starting baseline fitted to measured run times (0.2 s) [ASSUMED]. Every "
                       "estimated print time adds features × this. Blank = not timed (shutter cycles counted, not "
                       "timed).",
    "echem_tab": "Adds an Echem tab beside the views: the design's diffusion map (concentration, flow lines, dead-end "
                 "pores, tortuosity), a 3D unit cell checked against the TauFactor table, the math with this design's "
                 "numbers and the battery check with its profile through the thickness. Remembered on this computer.",
    "confirm": "Tick to record the three values as yours even where they equal the preset. A slice waits until each "
               "of arc diameter, layer height and critical angle is changed or confirmed (they are never assumed).",
}
#: the one line under the Slice option that can leave material out (with its before / after picture beside it)
THIN_LINE = "On: parts thinner than one trace print one trace wide. Off: they are left out."
ORDER_ITEMS = [("nearest", "Nearest", None, "Nearest feature next (default)"),
               ("chain", "Chain", None, "Chain — least travel"),
               ("rows", "Rows", None, "Rows — pillars first, row by row")]
EDGE_ITEMS = [("auto", "Auto", None, "Auto — by design (default)"),
              ("inset", "Inset", None, "Inset — edges on the design contour"),
              ("contour", "Full coverage", None, "Full coverage — beads on the contour")]

#: numeric settings: field → (group, label, unit, min, max, step, decimals)
NUM = {
    "arc_diameter_um": ("process", "Arc diameter", "µm", 1.0, 1000.0, 1.0, 2),
    "layer_height_um": ("process", "Layer height (est.)", "µm", 0.1, 200.0, 0.1, 3),
    "critical_angle_deg": ("process", "Critical angle", "°", 1.0, 90.0, 1.0, 2),
    "min_trace_um": ("process_more", "Min trace", "µm", 1.0, 1000.0, 1.0, 2),
    "clearance_um": ("process_more", "Clearance", "µm", 0.0, 5000.0, 5.0, 2),
    "scan_speed_mm_s": ("process_more", "Scan speed", "mm/s", 0.001, 100.0, 0.05, 3),
    "focus_ratio": ("process_more", "Focus ratio", "", 0.1, 50.0, 0.1, 3),
    "shutter_cycle_s": ("process_more", "Time per feature", "s", 0.0, 60.0, 0.01, 3),
    "growth_margin": ("process_more", "Growth margin", "", 0.0, 0.9, 0.05, 2),
    "pillar_max_diam_um": ("advanced", "Pillar max Ø", "µm", 1.0, 10000.0, 1.0, 2),
    "leaning_clearance_um": ("advanced", "Leaning clearance", "µm", 0.0, 10000.0, 10.0, 2),
    "line_width_um": ("advanced", "Bead width", "µm", 1.0, 1000.0, 1.0, 2),
}
TOGGLES = {  # key → (group, label, default)
    "square_fillets": ("rules", "Square off 3D edge fillets", True),
    "outline_only": ("rules", "Outlines only, no infill (vase mode)", False),
    "thin_widen": ("rules", "Keep thin features as one trace", True),   # off leaves them out: said in place
    "growth_match": ("rules", "Match growth to the layer height", True),      # v1.3: ≤ 6 words
    "short_strokes": ("rules", "Warn where short lines build cones", True),
    "cal_box": ("rules", "10 mm calibration square", False),     # v1.3 fix round: CALIB_BOX: its tooltip
    "alternate_starts": ("rules", "Alternate path start ends", False),  # beside the print order (lisp.order)
    "lead_in": ("rules", "Lead-in on closed loops", False),
    "reference_set": ("rules", "Reference pillar and wall", False),
}


@dataclass
class SettingsState:
    """What the pipeline / generators receive (the Streamlit `sidebar_profile()` namespace + v0.8 `edge`)."""
    nozzle: Any
    prof: Any                      # ProcessProfile (None when the preset table is broken)
    passes: int
    cal: Optional[float]           # 10.0 when CALIB_BOX is on, else None
    workers: Optional[int]
    square_fillets: bool
    outline_only: bool
    thin: str                      # "widen" | "drop"
    growth: str                    # "auto" | "off"
    order: str                     # "nearest" | "chain" | "rows"
    edge: str                      # "auto" | "inset" | "contour"
    confirmed: bool
    valid: bool = True             # every field holds a valid value
    error: Optional[str] = None
    alternate_starts: bool = False  # the print order's starts change layer by layer (lisp.order)
    lead_in: bool = False           # closed paths start a lead-in before their seam (lisp.order)
    reference_set: bool = False    # a reference pillar and wall beside the part in every file (ajslice.refset)


class ToggleRow(QWidget):
    """A checkbox row of the settings (searchable); the text wraps (a QCheckBox's own text cannot)."""

    def __init__(self, key: str, text: str, default: bool, help_text: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.key = key
        self.default = default
        self.search_text = f"{text} {key} {help_text}".casefold()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 3, 0, 3)
        lay.setSpacing(8)
        self.box = QCheckBox(self)
        self.box.setChecked(default)
        self.box.setToolTip(help_text)
        self.box.setAccessibleName(text)
        self.text = label(text, None, wrap=True, parent=self)
        self.text.setProperty("uiText", "label")       # v1.3: a check box's label (≤ 6 words), not a caption
        self.text.setToolTip(help_text)
        self.text.setCursor(Qt.CursorShape.PointingHandCursor)
        self.text.mousePressEvent = lambda ev: self.box.toggle() if self.box.isEnabled() else None
        lay.addWidget(self.box, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.text, 1)
        self.setMinimumHeight(T.SIZE["row_h"])

    def matches(self, q: str) -> bool:
        return not q or q.casefold() in self.search_text


def explain_row(row: "ToggleRow", line: str, picture: str) -> None:
    """Put a one-line explanation and a before / after picture (`illustrations.OptionPicture`) under a toggle row's
    label, inside the row (a search shows or hides them with it)."""
    from .illustrations import OptionPicture
    note = label(line, "caption", wrap=True)
    note.setToolTip(row.box.toolTip())
    pic = OptionPicture(picture)
    lay = row.layout()
    lay.removeWidget(row.text)
    col = QVBoxLayout()
    col.setSpacing(3)
    col.addWidget(row.text)
    col.addWidget(note)
    prow = QHBoxLayout()                    # the picture keeps its width; the column still takes the row's width
    prow.setContentsMargins(0, 0, 0, 0)
    prow.addWidget(pic)
    prow.addStretch(1)
    col.addLayout(prow)
    lay.addLayout(col, 1)
    row.note, row.picture = note, pic
    row.search_text += f" {line} remove removed removing left out".casefold()


class SegRow(QWidget):
    """A label above a segmented control (searchable)."""

    def __init__(self, key: str, text: str, items, current: str, help_text: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.key = key
        self.search_text = f"{text} {key} {help_text} " + " ".join(str(i[1]) for i in items).casefold()
        self.search_text = self.search_text.casefold()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 4, 0, 2)
        lay.setSpacing(4)
        self.label = label(text, "label", parent=self)
        self.label.setToolTip(help_text)
        self.seg = SegmentedControl(items, current=current, stretch=True, parent=self)
        self.seg.setToolTip(help_text)
        lay.addWidget(self.label)
        lay.addWidget(self.seg)

    def matches(self, q: str) -> bool:
        return not q or q.casefold() in self.search_text


class SettingsPanel(QFrame):
    """The left panel.  `changed` fires on every edit (the window debounces the heavy follow-ups)."""

    changed = Signal()
    presetChanged = Signal(object)
    inkChanged = Signal()                  # v1.1 (G2): Settings › Ink (the electrode card's areal loading)
    echemToggled = Signal(bool)            # v1.3: Settings › Ink › Show Echem tab (the shell remembers it)

    def __init__(self, parent: Optional[QWidget] = None, *, nozzle: Any = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "panel")
        self.setObjectName("SettingsPanel")
        self._rows: dict[str, ParamRow] = {}
        self._toggles: dict[str, ToggleRow] = {}
        self._segs: dict[str, SegRow] = {}
        self._groups: dict[str, CollapsibleSection] = {}
        self._group_rows: dict[str, list[QWidget]] = {}
        self._saved_expand: Optional[dict[str, bool]] = None
        self._defaults: dict[str, Optional[float]] = {}
        self._state: Optional[SettingsState] = None
        self._error = A.preset_error_line()
        opts = H.nozzle_options() if not self._error else []
        self._nozzle = nozzle if nozzle in opts else (opts[0] if opts else None)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QFrame(self)
        head.setProperty("role", "panel-head")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(16, 12, 16, 12)
        hl.setSpacing(8)
        tr = QHBoxLayout()
        tr.addWidget(label("Settings", "title"))
        tr.addStretch(1)
        self._changed_lbl = label("", "caption")
        tr.addWidget(self._changed_lbl)
        hl.addLayout(tr)
        self.search = SearchField("Search settings  (Ctrl+F)")
        self.search.textChanged.connect(self._filter)
        hl.addWidget(self.search)
        outer.addWidget(head)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self._body = QVBoxLayout(inner)
        self._body.setContentsMargins(16, 8, 14, 16)
        self._body.setSpacing(4)
        self.scroll.setWidget(inner)
        outer.addWidget(self.scroll, 1)

        self._no_match = label("", "muted", wrap=True)          # a search without a match says so
        self._no_match.hide()
        self._body.addWidget(self._no_match)
        if self._error:
            self._body.addWidget(Banner("fail", A.esc(self._error)))
            self._body.addStretch(1)
            return
        self._build()
        self._body.addStretch(1)
        self._apply_preset(self._nozzle, emit=False)

    # ------------------------------------------------------------------ build
    def _group(self, key: str, title: str, expanded: bool = True) -> CollapsibleSection:
        g = CollapsibleSection(title, expanded=expanded, key=key)
        self._groups[key] = g
        self._group_rows[key] = []
        self._body.addWidget(g)
        return g

    def _num_row(self, f: str) -> ParamRow:
        grp, text, unit, lo, hi, step, dec = NUM[f]
        optional = f in ("pillar_max_diam_um", "line_width_um", "shutter_cycle_s")
        fld = NumberField(minimum=lo, maximum=hi, step=step, decimals=dec, optional=optional, unit=unit)
        row = ParamRow(f, text, fld, help_text=HELP.get(f, ""), field_w=104)
        fld.valueEdited.connect(lambda _v, f=f: self._edited(f))
        fld.validityChanged.connect(lambda _ok, _m: self._emit())
        row.resetRequested.connect(lambda f=f: self._reset(f))
        self._rows[f] = row
        self._groups[grp].body.addWidget(row)
        self._group_rows[grp].append(row)
        return row

    def _toggle(self, key: str) -> ToggleRow:
        grp, text, default = TOGGLES[key]
        r = ToggleRow(key, text, default, HELP.get(key, ""))
        r.box.toggled.connect(lambda _on: self._emit())
        self._toggles[key] = r
        self._groups[grp].body.addWidget(r)
        self._group_rows[grp].append(r)
        return r

    def _build(self) -> None:
        # Machine & nozzle
        g = self._group("machine", "Machine & nozzle")
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip(HELP["nozzle"])
        for n in H.nozzle_options():                   # v1.3: id + machine; the full label is the tooltip
            self.preset_combo.addItem(A.preset_short(n), n)
            self.preset_combo.setItemData(self.preset_combo.count() - 1, A.preset_label(n),
                                          Qt.ItemDataRole.ToolTipRole)
        self.preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(12)
        self.preset_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.preset_combo.activated.connect(self._combo_picked)
        pr = QWidget()
        pl = QVBoxLayout(pr)
        pl.setContentsMargins(22, 0, 0, 0)
        pl.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(label("Preset", "label"))
        top.addStretch(1)
        self.preset_tag = TagLabel("measured", "measured")
        top.addWidget(self.preset_tag)
        pl.addLayout(top)
        pl.addWidget(self.preset_combo)
        self.preset_src = label("", "caption", wrap=True)
        pl.addWidget(self.preset_src)
        # a preset fitted on the coupon with a growth range: the low end the leans are judged at (hidden otherwise)
        self.preset_growth = label("", "caption", wrap=True)
        self.preset_growth.hide()
        pl.addWidget(self.preset_growth)
        pr.search_text = ("preset nozzle machine system aj300 " + HELP["nozzle"]).casefold()
        pr.matches = lambda q, w=pr: not q or q.casefold() in w.search_text
        g.body.addWidget(pr)
        self._group_rows["machine"].append(pr)

        # Process: the three values first, then the confirmation
        self._group("process", "Process")
        for f in ("arc_diameter_um", "layer_height_um", "critical_angle_deg"):
            self._num_row(f)
        self.confirm_frame = QFrame()
        self.confirm_frame.setProperty("role", "callout")
        cl = QVBoxLayout(self.confirm_frame)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(2)
        self.confirm = QCheckBox("These are my values")
        self.confirm.setToolTip(HELP["confirm"])
        self.confirm.toggled.connect(lambda _on: self._emit())
        cl.addWidget(self.confirm)
        self.confirm_note = must_read(label("", "caption", wrap=True))      # v1.6 (G12): read to go on
        cl.addWidget(self.confirm_note)
        cw = QWidget()
        cwl = QVBoxLayout(cw)
        cwl.setContentsMargins(22, 2, 0, 6)
        cwl.addWidget(self.confirm_frame)
        cw.search_text = ("these are my values confirm arc diameter droplet layer height critical angle "
                          + HELP["confirm"]).casefold()
        cw.matches = lambda q, w=cw: not q or q.casefold() in w.search_text
        self._groups["process"].body.addWidget(cw)
        self._group_rows["process"].append(cw)
        # v1.6: the preset and the three values are what a lab-mate sets; the rest of the process
        # folds under "More process values" (a search opens it).  It folds once the panel has been laid out, so
        # every row has its place (the pill under its label) when it is opened
        self._group("process_more", "More process values", expanded=True)
        self._more_open: Optional[bool] = False
        for f in ("min_trace_um", "clearance_um", "scan_speed_mm_s", "shutter_cycle_s", "focus_ratio", "growth_margin"):
            self._num_row(f)
        self.passes = NumberField(minimum=1, maximum=200, step=1, integer=True, value=1)
        prow = ParamRow("passes", "Passes", self.passes, help_text=HELP["passes"], field_w=104)
        prow.resetRequested.connect(lambda: (self.passes.setValue(1), self._emit()))
        self.passes.valueEdited.connect(lambda _v: self._emit())
        self.passes.validityChanged.connect(lambda _ok, _m: self._emit())
        self._rows["passes"] = prow
        self._groups["process_more"].body.addWidget(prow)
        self._group_rows["process_more"].append(prow)

        # Ink (v1.1 Phase 2, G2): what the electrode card's areal loading needs — optional, empty by default, kept for
        # this session only (never saved, never a typical value); turns it into an ink library
        self._group("ink", "Ink (electrode metrics)", expanded=False)
        self._ink_fields: dict = {}
        from ..electrode import INK_KEYS, INK_OPTIONAL_KEYS
        for key, text, unit, lo, hi, dec in (("dried_density_g_cm3", "Dried density", "g/cm³", 0.001, 30.0, 3),
                                             ("solids_fraction", "Solids fraction", "", 0.001, 1.0, 3),
                                             ("active_fraction", "Active fraction", "", 0.001, 1.0, 3)):
            fld = NumberField(minimum=lo, maximum=hi, step=0.05, decimals=dec, optional=True, unit=unit,
                              placeholder="—")
            tip = (INK_KEYS.get(key) or INK_OPTIONAL_KEYS.get(key) or "") + (
                " — optional; without it the areal loading stays [MISSING]" if key in INK_KEYS else " — optional")
            row = ParamRow(f"ink_{key}", text, fld, help_text=tip, field_w=104)
            fld.valueEdited.connect(lambda _v: self.inkChanged.emit())
            fld.validityChanged.connect(lambda _ok, _m: self.inkChanged.emit())
            row.resetRequested.connect(lambda f=fld: (f.setValue(None), self.inkChanged.emit()))
            self._ink_fields[key] = fld
            self._groups["ink"].body.addWidget(row)
            self._group_rows["ink"].append(row)
        self.ink_name = QLineEdit("")
        self.ink_name.setPlaceholderText("optional")
        self.ink_name.textEdited.connect(lambda _t: self.inkChanged.emit())
        nrow = ParamRow("ink_name", "Ink name", self.ink_name, help_text="Shown with the loading (optional).",
                        field_w=104)
        self._groups["ink"].body.addWidget(nrow)
        self._group_rows["ink"].append(nrow)
        note = label("Kept for this session only — never a typical value.", "caption", wrap=True)   # v1.3
        note.setToolTip("Kept for this session only. The areal loading uses these two values and never a typical "
                        "one.")
        nw = QWidget()
        nwl = QVBoxLayout(nw)
        nwl.setContentsMargins(22, 0, 0, 4)
        nwl.addWidget(note)
        nw.search_text = "ink dried density solids fraction active loading electrode".casefold()
        nw.matches = lambda q, w=nw: not q or q.casefold() in w.search_text
        self._groups["ink"].body.addWidget(nw)
        self._group_rows["ink"].append(nw)
        # v1.3: the Echem tab — off by default; the shell keeps the choice per user (its Prefs)
        self.echem_row = ToggleRow("echem_tab", "Show Echem tab", False, HELP["echem_tab"])
        self.echem_row.search_text += " diffusion tortuosity battery echem".casefold()
        self.echem_row.box.toggled.connect(self.echemToggled.emit)
        self._groups["ink"].body.addWidget(self.echem_row)
        self._group_rows["ink"].append(self.echem_row)
        # 1.4: one line under the switch's label (inside its row: the search hides both) — it is a view
        self.echem_note = label("A view beside Layer and Split: diffusion map, battery check.", "caption")
        _rl = self.echem_row.layout()
        _rl.removeWidget(self.echem_row.text)
        _col = QVBoxLayout()
        _col.setSpacing(1)
        _col.addWidget(self.echem_row.text)
        _col.addWidget(self.echem_note)
        _rl.addLayout(_col, 1)

        # Rules & paths
        self._group("rules", "Rules & paths")
        for key in ("square_fillets", "outline_only", "thin_widen", "growth_match", "short_strokes"):
            self._toggle(key)
        explain_row(self._toggles["thin_widen"], THIN_LINE, "thin")      # off leaves material out: said in place
        for key, text, items, cur in (("print_order", "Print order within a layer", ORDER_ITEMS, "nearest"),
                                      ("edge", "Fill edges", EDGE_ITEMS, "auto")):
            r = SegRow(key, text, items, cur, HELP[key])
            r.seg.changed.connect(lambda _k: self._emit())
            self._segs[key] = r
            self._groups["rules"].body.addWidget(r)
            self._group_rows["rules"].append(r)
            if key == "print_order":                    # the two start switches, beside the order they change
                self._toggle("alternate_starts")
                self._toggle("lead_in")
        self._toggle("cal_box")
        self._toggle("reference_set")

        # Advanced
        self._group("advanced", "Advanced", expanded=False)
        for f in ("pillar_max_diam_um", "leaning_clearance_um", "line_width_um"):
            self._num_row(f)
        self.workers = NumberField(minimum=1, maximum=64, step=1, integer=True, optional=True,
                                   placeholder=f"auto: {H.auto_workers()}")
        wrow = ParamRow("workers", "Worker processes", self.workers, help_text=HELP["workers"], field_w=104)
        wrow.resetRequested.connect(lambda: (self.workers.setValue(None), self._emit()))
        self.workers.valueEdited.connect(lambda _v: self._emit())
        self.workers.validityChanged.connect(lambda _ok, _m: self._emit())
        self._rows["workers"] = wrow
        self._groups["advanced"].body.addWidget(wrow)
        self._group_rows["advanced"].append(wrow)
        self.prov_section = CollapsibleSection("Provenance lines", expanded=False, key="provenance")
        self.prov_text = QPlainTextEdit()
        self.prov_text.setProperty("role", "log")
        self.prov_text.setReadOnly(True)
        self.prov_text.setMinimumHeight(150)
        self.prov_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.prov_section.body.addWidget(label("Written into every header.", "caption"))
        self.prov_section.body.addWidget(self.prov_text)
        self.supplied_lbl = label("", "caption", wrap=True)
        self.prov_section.body.addWidget(self.supplied_lbl)
        pw = QWidget()
        pwl = QVBoxLayout(pw)
        pwl.setContentsMargins(22, 0, 0, 0)
        pwl.addWidget(self.prov_section)
        pw.search_text = "provenance lines user_supplied headers".casefold()
        pw.matches = lambda q, w=pw: not q or q.casefold() in w.search_text
        self._groups["advanced"].body.addWidget(pw)
        self._group_rows["advanced"].append(pw)

    # ------------------------------------------------------------------ v1.1 (G2): the ink
    def ink(self) -> dict:
        """The ink as a plain dict (only the filled, valid fields; {} = none given) — `electrode.INK_KEYS` names."""
        out: dict = {}
        for k, f in getattr(self, "_ink_fields", {}).items():
            if f.isValid() and f.value() is not None:
                out[k] = float(f.value())
        nm = self.ink_name.text().strip() if hasattr(self, "ink_name") else ""
        if nm and (out or nm == getattr(self, "library_ink", None)):   # v1.1 G4: an ink of inks.csv travels by its
            out["name"] = nm                                           # id (undo, projects) even with no value yet
        return out

    def set_ink(self, ink: Optional[dict]) -> None:
        """Fill the ink fields (tests, demos, a later ink library); None / {} clears them."""
        ink = dict(ink or {})
        for k, f in getattr(self, "_ink_fields", {}).items():
            f.setValue(ink.get(k))
        if hasattr(self, "ink_name"):
            self.ink_name.setText(str(ink.get("name") or ""))
        self.inkChanged.emit()

    def echem_tab(self) -> bool:
        """v1.3: Show Echem tab is ticked."""
        row = getattr(self, "echem_row", None)
        return bool(row is not None and row.box.isChecked())

    def set_echem_tab(self, on: bool, *, emit: bool = True) -> None:
        """Tick / untick Show Echem tab (the shell restores the user's choice with emit=False)."""
        row = getattr(self, "echem_row", None)
        if row is None:
            return
        if not emit:
            row.box.blockSignals(True)
        try:
            row.box.setChecked(bool(on))
        finally:
            row.box.blockSignals(False)

    def focus_ink(self) -> None:
        g = self._groups.get("ink")
        if g is not None:
            g.set_expanded(True)
            f = self._ink_fields.get("dried_density_g_cm3")
            if f is not None:
                self.scroll.ensureWidgetVisible(f)
                f.setFocus()

    # ------------------------------------------------------------------ preset
    def nozzle(self):
        return self._nozzle

    def set_nozzle(self, nozzle) -> None:
        if self._error or nozzle == self._nozzle:
            return
        self._apply_preset(nozzle, emit=True)

    def _combo_picked(self, i: int) -> None:
        n = self.preset_combo.itemData(i)
        if n != self._nozzle:
            self._apply_preset(n, emit=True)

    def _apply_preset(self, nozzle, emit: bool) -> None:
        """A new preset: every value restarts from it and the confirmation is cleared (Streamlit keyed its widgets per
        nozzle — a new nozzle → widgets restart from that preset)."""
        self._nozzle = nozzle
        d = A.preset_defaults(nozzle)
        self._defaults = dict(d)
        i = self.preset_combo.findData(nozzle)
        if i >= 0:
            self.preset_combo.setCurrentIndex(i)
        for f, row in self._rows.items():
            if f in NUM:
                fld: NumberField = row.field
                if f in ("line_width_um", "shutter_cycle_s"):     # optional only when the preset has no value
                    has = d.get(f) is not None
                    fld._opt = not has
                    fld.setPlaceholderText("" if has else
                                           f"auto: {float(d['arc_diameter_um']) * 55.0 / 30.0:.3g}")
                if f == "pillar_max_diam_um":
                    fld.setPlaceholderText(f"auto: {4.0 * float(d['arc_diameter_um']):g}")
                if f == "shutter_cycle_s":
                    fld.setPlaceholderText("not timed")
                fld.setValue(d.get(f))
        self.confirm.blockSignals(True)
        self.confirm.setChecked(False)
        self.confirm.blockSignals(False)
        self.preset_tag.setVisible(A.preset_is_measured(nozzle))
        tp = Path(A.preset_table_path())
        # v1.3 fix round (2026-11-07): which table in words; its file (and $AJSLICE_NOZZLES) is the tooltip
        own = bool(os.environ.get("AJSLICE_NOZZLES"))
        self.preset_src.setText("From your preset table" if own else "Built-in preset table")
        self.preset_src.setToolTip(f"{tp}" + (" ($AJSLICE_NOZZLES)" if own else "") + f"\n\n{HELP['nozzle']}")
        cap, tip = A.preset_growth_line(nozzle)
        self.preset_growth.setText(cap)
        self.preset_growth.setToolTip(tip)
        self.preset_growth.setVisible(bool(cap))
        self.presetChanged.emit(nozzle)
        self._emit() if emit else self._refresh()

    # ------------------------------------------------------------------ edits
    def _edited(self, f: str) -> None:
        if f == "arc_diameter_um":                  # the auto placeholders follow the droplet
            v = self._rows[f].field.value()
            if v:
                self._rows["pillar_max_diam_um"].field.setPlaceholderText(f"auto: {4.0 * float(v):g}")
                if self._defaults.get("line_width_um") is None:
                    self._rows["line_width_um"].field.setPlaceholderText(f"auto: {float(v) * 55.0 / 30.0:.3g}")
        self._emit()

    def set_values(self, values: dict, *, nozzle: Any = None) -> None:
        """v1.1 A2: another panel (the optimizer sheet, the joint coupon page) changes the ONE active profile — the
        preset first when given (its values restart from it, as a pick in the header does), then the fields, ONE
        `changed` signal."""
        if self._error:
            return
        if nozzle is not None and nozzle != self._nozzle:
            self._apply_preset(nozzle, emit=False)
        from ..model import read_old_names            # a value under its earlier name is read as its field
        for f, v in read_old_names(values or {}, "The Settings values").items():
            row = self._rows.get(f)
            if row is not None and f in NUM:
                row.field.setValue(None if v is None else float(v))
        self._emit()

    def set_passes(self, n: int) -> None:
        """v1.1 A5: the shape card's Layers and this Passes field are one value (each mirrors the other)."""
        n = max(1, int(n))
        if int(self.passes.value() or 1) == n:
            return
        self.passes.setValue(n)
        self._emit()

    def _reset(self, f: str) -> None:
        self._rows[f].field.setValue(self._defaults.get(f))
        self._emit()

    # ------------------------------------------------------------------ the Settings navigator writes here
    def set_field(self, f: str, v: Optional[float]) -> None:
        """A value typed in the Settings navigator: the same path as an edit in this panel (one `changed`). The
        panel's field holds the value; the navigator only shows it."""
        if self._error:
            return
        if f in NUM and f in self._rows:
            self._rows[f].field.setValue(None if v is None else float(v))
            self._edited(f)
        elif f == "passes":
            self.passes.setValue(max(1, int(v or 1)))
            self._emit()
        elif f == "workers":
            self.workers.setValue(None if v is None else int(v))
            self._emit()

    def reset_field(self, f: str) -> None:
        """The navigator's reset of a row: what this panel's reset does."""
        if f in NUM and f in self._rows:
            self._reset(f)
        elif f == "passes":
            self.passes.setValue(1)
            self._emit()
        elif f == "workers":
            self.workers.setValue(None)
            self._emit()

    def field_changed(self, f: str) -> bool:
        """The row shows "changed from the preset" (its dot or its reset button)."""
        row = self._rows.get(f)
        return bool(row is not None and (row.reset.isVisibleTo(row) or row._dot.isVisibleTo(row)))

    def _emit(self) -> None:
        self._refresh()
        self.changed.emit()

    def values(self) -> dict[str, Optional[float]]:
        """The numeric values as the Streamlit `vals` dict (None = blank → the preset / auto)."""
        out: dict[str, Optional[float]] = {}
        for f in NUM:
            v = self._rows[f].field.value()
            out[f] = None if v is None else float(v)
        return out

    def state(self) -> SettingsState:
        if self._state is None:
            self._state = self._compute()
        return self._state

    def _compute(self) -> SettingsState:
        if self._error:
            return SettingsState(None, None, 1, None, None, True, False, "widen", "auto", "nearest", "auto", False,
                                 valid=False, error=self._error)
        confirm = self.confirm.isChecked()
        err = None
        try:
            prof = A.build_profile(self._nozzle, self.values(),
                                   confirmed=H.CRITICAL_USER_FIELDS if confirm else ())
        except Exception as exc:                    # a preset that cannot build a profile: one line
            prof, err = None, f"{exc.__class__.__name__}: {exc}"
        if prof is not None and not self._toggles["short_strokes"].box.isChecked():
            import dataclasses                       # the short-stroke warning off: a rule, not a value you typed
            prof = dataclasses.replace(prof, short_stroke_check=False)
        valid = all(r.field.isValid() for r in self._rows.values() if isinstance(r.field, NumberField))
        w = self.workers.value()
        return SettingsState(
            nozzle=self._nozzle, prof=prof, passes=int(self.passes.value() or 1),
            cal=(10.0 if self._toggles["cal_box"].box.isChecked() else None),
            workers=None if w is None else int(w),
            square_fillets=self._toggles["square_fillets"].box.isChecked(),
            outline_only=self._toggles["outline_only"].box.isChecked(),
            thin="widen" if self._toggles["thin_widen"].box.isChecked() else "drop",
            growth="auto" if self._toggles["growth_match"].box.isChecked() else "off",
            order=self._segs["print_order"].seg.current() or "nearest",
            edge=self._segs["edge"].seg.current() or "auto",
            confirmed=confirm, valid=valid and prof is not None, error=err,
            alternate_starts=self._toggles["alternate_starts"].box.isChecked(),
            lead_in=self._toggles["lead_in"].box.isChecked(),
            reference_set=self._toggles["reference_set"].box.isChecked())

    def _refresh(self) -> None:
        """Recompute the profile; re-tag every row (provenance depends on what you changed)."""
        self._state = None
        st = self.state()
        prof = st.prof
        n_changed = 0
        for f, row in self._rows.items():
            if f in NUM:
                v = row.field.value()
                d = self._defaults.get(f)
                ch = (v is not None) if d is None else (v is None or abs(float(v) - float(d)) > 1e-9 * max(1.0, abs(float(d))))
                row.set_changed(ch)
                n_changed += int(ch)
                if prof is not None:
                    row.set_tags(A.field_tags(prof, f), A.prov_source(prof, f))
            elif f == "passes":
                ch = int(self.passes.value() or 1) != 1
                row.set_changed(ch)
            elif f == "workers":
                row.set_changed(self.workers.value() is not None)
        self._changed_lbl.setText(f"{n_changed} changed from the preset" if n_changed else "")
        # the confirmation callout
        if prof is not None:
            unconf = H.unconfirmed_critical(prof)
            sev = "ok" if not unconf else "warn"
            set_prop(self.confirm_frame, "status", sev)
            self.confirm_note.setText(                 # v1.3: one line; the values in its tooltip
                "Arc diameter, layer height and critical angle are recorded as yours." if not unconf else
                "Still from the preset — a slice waits for this.")
            self.confirm_note.setToolTip("" if not unconf else
                                         "Arc diameter, layer height and critical angle — still from the preset: "
                                         + "; ".join(unconf) + ".")
            self.prov_text.setPlainText("\n".join(prof.provenance_lines()))
            from ..model import record_names              # the names the header and the provenance lines use
            self.supplied_lbl.setText("user_supplied: " + (", ".join(record_names(prof.user_supplied)) or "none"))
        self._groups["process"].set_summary("")

    # ------------------------------------------------------------------ search / focus
    def _filter(self, text: str) -> None:
        q = text.strip()
        if q and self._saved_expand is None:
            self._saved_expand = {k: g.expanded() for k, g in self._groups.items()}
        for key, g in self._groups.items():
            rows = self._group_rows.get(key, [])
            vis = [r for r in rows if r.matches(q)]
            for r in rows:
                r.setVisible(r in vis)
            g.setVisible(bool(vis))
            if q and vis:
                g.set_expanded(True, emit=False)
            g.set_summary(f"{len(vis)} match{'es' if len(vis) != 1 else ''}" if q and vis else "")
        none = bool(q) and all(g.isHidden() for g in self._groups.values())
        self._no_match.setText(f"No setting matches “{q}”. Try a shorter word, or clear the search (Esc)." if none
                               else "")
        self._no_match.setVisible(none)
        if not q and self._saved_expand is not None:
            for k, on in self._saved_expand.items():
                self._groups[k].set_expanded(on, emit=False)
            self._saved_expand = None

    def focus_search(self) -> None:
        self.search.setFocus()
        self.search.selectAll()

    def focus_confirm(self) -> None:
        """Open Process, scroll to the confirmation and focus it (the header's confirm indicator)."""
        if self._error:
            return
        self.search.clear()
        self._groups["process"].set_expanded(True, emit=False)
        QTimer.singleShot(0, lambda: (self.scroll.ensureWidgetVisible(self.confirm_frame, 0, 40),
                                      self.confirm.setFocus()))

    def groups(self) -> dict[str, CollapsibleSection]:
        return dict(self._groups)

    def expanded_state(self) -> dict[str, bool]:
        return {k: g.expanded() for k, g in self._groups.items()}

    def set_expanded_state(self, d: dict) -> None:
        for k, on in (d or {}).items():
            if k in self._groups:
                self._groups[k].set_expanded(bool(on), emit=False)
            if k == "process_more" and getattr(self, "_more_open", None) is not None:
                self._more_open = bool(on)              # v1.6 (G6): the user's own choice wins the first fold

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        if getattr(self, "_more_open", None) is not None:
            QTimer.singleShot(0, self._fold_more)

    def _fold_more(self) -> None:
        """v1.6 (G6): the first fold of *More process values*, after the rows were laid out (once)."""
        if self._more_open is None or "process_more" not in self._groups:
            return
        from PySide6.QtCore import QCoreApplication, QEvent
        QCoreApplication.sendPostedEvents(None, int(QEvent.Type.LayoutRequest))
        want, self._more_open = self._more_open, None
        if not self.search.text().strip():
            self._groups["process_more"].set_expanded(want, emit=False)

    def rows(self) -> dict[str, ParamRow]:
        return dict(self._rows)

    def toggles(self) -> dict[str, ToggleRow]:
        return dict(self._toggles)

    def segs(self) -> dict[str, SegRow]:
        return dict(self._segs)

    def retheme(self, theme: str) -> None:
        self._refresh()
