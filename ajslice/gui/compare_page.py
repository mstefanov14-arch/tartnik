"""
ajslice.gui.compare_page — *Compare print…*: a top view of a print laid over its design, and what differs.

The work is `ajslice.calib_images.overlay.as_printed_overlay` (docs/CALIBRATION_IMAGES.md): the image's dark deposits
are matched to the design's features by the design's own spacing (pitch); per copy of the design in the image and per
feature it lists found / missing / joined to a larger deposit / outside the image, the base's offset from where the
design puts it, the printed width against the drawn bead and the arc diameter, and the trail of a leaning column;
deposits that match no feature are extras.  A placement the image cannot tell from its mirror image, or from the
pattern shifted by one pitch, is said so (first, above the picture) — never forced.

The page: pick the top view and its design — the plan on screen (taken as it is: nothing is sliced again) or a `.lsp`
the program wrote; the scale from two clicks on a scale bar and its typed label, a typed µm per pixel, or searched; how
many copies to look for; *Compare* runs in the background and can be cancelled; the picture with the plan drawn over it
in status colours (with a legend), a table per copy and feature, the extras; *Save results* writes the picture,
differences.csv, summary.txt and provenance.json into a folder the user picks — never the image's folder.

Every value is the program's own estimate.  The image is read in place and never changed.
"""
from __future__ import annotations

import html
import logging
import math
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import tokens as T
from .calib_page import IMAGE_FILTER, ImageCanvas
from .sheets import Sheet
from .widgets import (Banner, Button, NumberField, ParamRow, SegmentedControl, StatusLine, clear_layout, label,
                      set_line)

log = logging.getLogger("ajslice.gui")

#: the status of a feature in words (the table, the legend)
STATUS_WORDS = {"found": "found", "merged": "joined", "missing": "missing", "outside": "outside the image",
                "extra": "extra"}
#: the order the legend lists them in
LEGEND = ("found", "merged", "missing", "outside", "extra")
DESIGN_ITEMS = [("plan", "Current plan", None, "The design on screen, as it is (nothing is sliced again)"),
                ("file", "Design file", None, "A .lsp the program wrote (or a feature map .json)")]
SCALE_ITEMS = [("search", "Search", None, "The scale is searched; the design's own spacing sets it"),
               ("bar", "Scale bar", None, "Two clicks on the bar's ends and the length you type (the label is not "
                                          "read); the design's spacing sets the scale used, the bar checks it"),
               ("given", "µm per pixel", None, "The image's scale if you know it; the design's spacing sets the scale "
                                               "used, yours checks it")]
COLS = ("Copy", "Feature", "Status", "Offset", "Width", "Drawn bead", "Width − bead", "Trail")
#: the job's slot on the window's worker
SLOT = "compare_print"
#: copies looked for at most, by default (the command line's default)
COPIES_DEFAULT = 4
#: the rotation searched, ± degrees (the command line's default: any rotation)
MAX_ROTATION_DEG = 180.0
DESIGN_FILTER = "Design (*.lsp *.json)"


# --------------------------------------------------------------------------- #
# Qt-free: the job and the rows
# --------------------------------------------------------------------------- #
def run_compare(image, design, *, um_per_px: Optional[float] = None, bar: Optional[dict] = None,
                copies: int = COPIES_DEFAULT):
    """The as-printed overlay of `image` (a path or a calib_images Image) on `design` (a BuildPlan, a .lsp / .json
    path): the scale from two clicks on a bar and its typed length (`bar` {"p0", "p1", "length_um"}), else a typed
    µm per pixel, else searched."""
    from ..calib_images import overlay as OV
    from ..calib_images.scale import load_image, scale_from_bar
    from ..calib_images.types import Image
    img = image if isinstance(image, Image) else load_image(image)
    scale = None
    if bar and bar.get("p0") is not None and bar.get("p1") is not None and bar.get("length_um"):
        scale = scale_from_bar(img, bar["p0"], bar["p1"], float(bar["length_um"]))
    return OV.as_printed_overlay(img, design, um_per_px=None if scale is not None else um_per_px, scale=scale,
                                 max_rotation_deg=MAX_ROTATION_DEG, max_copies=int(copies))


def _fmt(v, unit: str = "µm", nd: int = 0) -> str:
    if v is None or v == "":
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "—"
    return f"{x:+.{nd}f} {unit}" if unit == "±" else f"{x:.{nd}f} {unit}"


def table_rows(res) -> list:
    """One row per copy and feature (in copy order), then the extras: the cells the table shows, the row's status
    and its note."""
    out = []
    for r in res.rows:
        st = r.get("status", "")
        trail = "—"
        if r.get("trail_um") is not None:
            trail = _fmt(r["trail_um"]) + (f" of {_fmt(r['drawn_travel_um'])} drawn" if r.get("drawn_travel_um")
                                           else "")
        bead = r.get("drawn_bead_um")
        diff = r.get("width_minus_bead_um")
        out.append({"cells": [str(r.get("copy") or "—"), str(r.get("feature_id", "")), STATUS_WORDS.get(st, st),
                              _fmt(r.get("offset_um")) if r.get("offset_um") is not None else "—",
                              _fmt(r.get("width_um")) if r.get("width_um") is not None else "—",
                              _fmt(bead) if bead is not None else "—",
                              (f"{float(diff):+.0f} µm" if diff is not None else "—"), trail],
                    "status": st, "kind": r.get("kind", ""), "note": str(r.get("note") or ""),
                    "design": str(r.get("design") or "")})
    return out


def ambiguity_lines(res) -> list:
    """Every sentence saying the placement is not decisive (per copy), first on the page."""
    return [f"Copy {cf.number}: {a}" for cf in res.copies for a in cf.ambiguous]


def copy_lines(res) -> list:
    """Per copy: how it registered and what was found (the summary's lines, in the app's words)."""
    out = []
    for cf in res.copies:
        reg = cf.registration
        frame = [r for r in res.rows if r["kind"] == "feature" and r["copy"] == cf.number]
        n = {k: sum(1 for r in frame if r["status"] == k) for k in STATUS_WORDS}
        n_in = len(frame) - n["outside"]
        out.append(f"Copy {cf.number}: {n['found']} of {n_in} features found, {n['missing']} missing, {n['merged']} "
                   f"joined; registered on {cf.n_registered} of {cf.n_features}, rms {cf.rms_um:.1f} µm, "
                   f"{reg.um_per_px:.4g} µm/px, rotation {reg.rotation_deg:+.1f}° (est.)")
    return out


def out_dir_problem(out, image_path) -> Optional[str]:
    """The results never go into the image's folder or one inside it (the image is raw data)."""
    if image_path is None:
        return None
    o, q = Path(out).resolve(), Path(image_path).resolve().parent
    if o == q or q in o.parents:
        return f"{o} is the image's folder or inside it — the image is raw data; choose a folder beside it."
    return None


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #
class ComparePrintSheet(Sheet):
    """Compare print…: a top view over its design, the differences listed, the results saved."""

    compared = Signal(object)                # the OverlayResult shown

    def __init__(self, host: QWidget, *, bg: Any = None, toast: Optional[Callable] = None,
                 pick_image: Optional[Callable[[], Any]] = None, pick_design: Optional[Callable[[], Any]] = None,
                 pick_folder: Optional[Callable[[], Any]] = None, ask: Optional[Callable] = None,
                 plan: Optional[Callable[[], Any]] = None, theme: str = T.DEFAULT_THEME) -> None:
        super().__init__(host, "Compare print", width=1480, tall=True,
                         subtitle="A top view of a print over its design: what printed where.")
        self.subtitle.setToolTip("The design is registered on the image by its own spacing; each feature is listed as "
                                 "found, missing, joined or outside the image. The image is read in place and never "
                                 "changed.")
        self.bg, self.toast, self.theme = bg, toast, theme
        self._pick_image, self._pick_design, self._pick_folder = pick_image, pick_design, pick_folder
        self._ask, self._plan = ask, plan
        self.image_path: Optional[Path] = None
        self.image = None
        self.design_mode = "plan"
        self.design_path: Optional[Path] = None
        self.scale_mode = "search"
        self.bar: dict = {}
        self.um_per_px: Optional[float] = None
        self.copies = COPIES_DEFAULT
        self.result = None
        self.error = ""
        self.saved: Optional[dict] = None
        self._busy = False
        self._filling = False
        self._row_data: list = []
        b = self.body
        # ---------------- the image and its design
        r1 = QHBoxLayout()
        r1.setSpacing(10)
        self.b_image = Button("Pick image…", "secondary", icon_name="image",
                              tooltip="The top view of the print (optical, or a height map's picture); read in place, "
                                      "never changed")
        self.b_image.clicked.connect(self._image_clicked)
        r1.addWidget(self.b_image, 0)
        self.image_name = label("No image yet.", "caption", wrap=True)
        r1.addWidget(self.image_name, 1)
        b.addLayout(r1)
        r2 = QHBoxLayout()
        r2.setSpacing(10)
        self.design_seg = SegmentedControl(DESIGN_ITEMS, current="plan")
        self.design_seg.changed.connect(self._design_mode)
        r2.addWidget(self.design_seg, 0)
        self.b_design = Button("Choose file…", "secondary", icon_name="file-code",
                               tooltip="The .lsp that was printed (any print the program wrote), or a feature map")
        self.b_design.clicked.connect(self._design_clicked)
        r2.addWidget(self.b_design, 0)
        self.design_name = label("", "caption", wrap=True)
        r2.addWidget(self.design_name, 1)
        b.addLayout(r2)
        # ---------------- the scale and the copies
        r3 = QHBoxLayout()
        r3.setSpacing(10)
        self.scale_seg = SegmentedControl(SCALE_ITEMS, current="search")
        self.scale_seg.changed.connect(self._scale_mode)
        r3.addWidget(self.scale_seg, 0)
        self.bar_w = QWidget()
        bl = QHBoxLayout(self.bar_w)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(8)
        self.b_bar = Button("Click bar ends", "secondary", tooltip="Then click the scale bar's left and right ends on "
                                                                   "the picture")
        self.b_bar.setCheckable(True)
        self.b_bar.toggled.connect(self._bar_mode)
        bl.addWidget(self.b_bar)
        self.bar_len = NumberField(minimum=0.01, maximum=1e5, step=10.0, decimals=2, unit="µm", optional=True,
                                   placeholder="type it")
        self.bar_len.valueEdited.connect(self._bar_length)
        bl.addWidget(ParamRow("cp_bar_len", "Bar label", self.bar_len, field_w=120,
                              help_text="The length printed on the scale bar, typed (the label is not read)."))
        r3.addWidget(self.bar_w, 0)
        self.um_f = NumberField(minimum=0.001, maximum=1e4, step=0.1, decimals=4, unit="µm/px", optional=True,
                                placeholder="µm per pixel")
        self.um_f.valueEdited.connect(self._um_edited)
        self.um_row = ParamRow("cp_um", "Image scale", self.um_f, field_w=130,
                               help_text="Micrometres per pixel of the image, if you know it.")
        r3.addWidget(self.um_row, 0)
        self.copies_f = NumberField(minimum=1, maximum=8, step=1, decimals=0, integer=True, value=COPIES_DEFAULT)
        self.copies_f.valueEdited.connect(self._copies_edited)
        r3.addWidget(ParamRow("cp_copies", "Copies, at most", self.copies_f, field_w=70,
                              help_text="Look for at most this many copies of the design in the image."), 0)
        r3.addStretch(1)
        b.addLayout(r3)
        self.scale_line = label("", "caption", wrap=True)
        b.addWidget(self.scale_line)
        # ---------------- run
        r4 = QHBoxLayout()
        r4.setSpacing(10)
        self.b_compare = Button("Compare", "primary", icon_name="scan",
                                tooltip="Registers the design on the image, then lists every feature")
        self.b_compare.clicked.connect(lambda: self.compare())
        r4.addWidget(self.b_compare, 0)
        self.b_cancel = Button("Cancel", "secondary", tooltip="Stop the comparison (nothing is shown or saved)")
        self.b_cancel.clicked.connect(self.cancel)
        self.b_cancel.hide()
        r4.addWidget(self.b_cancel, 0)
        self.status = label("", "caption", wrap=True)
        r4.addWidget(self.status, 1)
        b.addLayout(r4)
        # ---------------- the ambiguity first, then the picture, the legend and the copies
        self.amb_box = QWidget()
        self.amb_lines = QVBoxLayout(self.amb_box)
        self.amb_lines.setContentsMargins(0, 0, 0, 0)
        self.amb_lines.setSpacing(2)
        self.amb_box.hide()
        b.addWidget(self.amb_box)
        main = QHBoxLayout()
        main.setSpacing(12)
        self.canvas = ImageCanvas()
        self.canvas.empty_text = "Pick a top view of the print"
        self.canvas.setFixedHeight(470)
        self.canvas.set_theme(theme)
        self.canvas.clicked.connect(self._canvas_clicked)
        main.addWidget(self.canvas, 1)
        side = QVBoxLayout()
        side.setSpacing(6)
        side.addWidget(label("Status colours", "overline"))
        from ..calib_images.overlay import STATUS_COLOURS
        for k in LEGEND:
            lb = label(f"<span style='color:{STATUS_COLOURS[k]}'>■</span> {html.escape(STATUS_WORDS[k])}", None,
                       rich=True)
            side.addWidget(lb)
        side.addSpacing(8)
        side.addWidget(label("Copies", "overline"))
        self.copy_box = QVBoxLayout()
        self.copy_box.setSpacing(2)
        side.addLayout(self.copy_box)
        self.notes_line = label("", "caption", wrap=True)
        side.addWidget(self.notes_line)
        side.addStretch(1)
        sw = QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(340)
        main.addWidget(sw, 0)
        b.addLayout(main)
        self.canvas_cap = label("Wheel to zoom, drag to pan, double-click to fit.", "caption", wrap=True)
        b.addWidget(self.canvas_cap)
        # ---------------- the table
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hh = self.table.horizontalHeader()
        for i in range(len(COLS)):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch if i == len(COLS) - 1 else
                                    QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(260)
        b.addWidget(self.table)
        self.extras_line = label("", "caption", wrap=True)
        b.addWidget(self.extras_line)
        self.out_banner = Banner("info", "")
        self.out_banner.hide()
        b.addWidget(self.out_banner)
        f = self.use_footer()
        f.addStretch(1)
        self.b_save = Button("Save results…", "primary", icon_name="save",
                             tooltip="The picture, differences.csv, summary.txt and provenance.json into a folder you "
                                     "pick — never the image's folder")
        self.b_save.clicked.connect(self._save_clicked)
        f.addWidget(self.b_save)
        self._refresh()

    # ------------------------------------------------------------------ inputs
    def open_sheet(self) -> None:
        super().open_sheet()
        self._refresh()                                   # the plan on screen may have changed (never re-sliced)

    def current_plan(self):
        try:
            return self._plan() if callable(self._plan) else None
        except Exception:
            log.info("the plan on screen", exc_info=True)
            return None

    def design(self):
        """What the overlay is laid from: the plan on screen as it is, or the design file; None when there is none."""
        if self.design_mode == "plan":
            return self.current_plan()
        return str(self.design_path) if self.design_path is not None else None

    def _image_clicked(self) -> None:
        p = self._pick_image() if callable(self._pick_image) else None
        if p is None and not callable(self._pick_image):
            from PySide6.QtWidgets import QFileDialog
            p, _ = QFileDialog.getOpenFileName(self, "The top view of the print", "", IMAGE_FILTER)
        if p:
            self.set_image(p)

    def set_image(self, path) -> bool:
        """Read the image (in place, never changed); the bar clicks and the result are cleared."""
        from ..calib_images.scale import load_image
        p = Path(path)
        try:
            img = load_image(p)
        except Exception as exc:
            self.image_name.setText(f"{p.name}: cannot read it ({exc.__class__.__name__})")
            self.image_name.setToolTip(str(exc))
            return False
        self.image_path, self.image = p, img
        self.bar = {k: v for k, v in self.bar.items() if k == "length_um"}
        self.canvas.set_image(img.pixels)
        self._clear_result()
        self._refresh()
        return True

    def _design_mode(self, mode: str) -> None:
        if self._filling:
            return
        self.set_design_mode(mode)

    def set_design_mode(self, mode: str) -> None:
        self.design_mode = "file" if mode == "file" else "plan"
        if self.design_mode == "file" and self.design_path is None and callable(self._pick_design):
            self._design_clicked()
        self._clear_result()
        self._refresh()

    def _design_clicked(self) -> None:
        p = self._pick_design() if callable(self._pick_design) else None
        if p is None and not callable(self._pick_design):
            from PySide6.QtWidgets import QFileDialog
            p, _ = QFileDialog.getOpenFileName(self, "The design that was printed", "", DESIGN_FILTER)
        if p:
            self.set_design_file(p)

    def set_design_file(self, path) -> None:
        self.design_path = Path(path)
        self.design_mode = "file"
        self._clear_result()
        self._refresh()

    def _scale_mode(self, mode: str) -> None:
        if self._filling:
            return
        self.set_scale_mode(mode)

    def set_scale_mode(self, mode: str) -> None:
        self.scale_mode = mode if mode in ("search", "bar", "given") else "search"
        if self.scale_mode != "bar":
            self.b_bar.setChecked(False)
        self._clear_result()
        self._refresh()

    def _bar_mode(self, on: bool) -> None:
        if on:
            self.bar.pop("p0", None)
            self.bar.pop("p1", None)
        self.canvas.set_mode("bar" if on else None, "Click the scale bar's left end, then its right end" if on else "")
        self._marks()

    def _canvas_clicked(self, x: float, y: float) -> None:
        if self.canvas.mode != "bar":
            return
        if self.bar.get("p0") is None or self.bar.get("p1") is not None:
            self.bar["p0"], self.bar["p1"] = [x, y], None
        else:
            self.set_bar(self.bar["p0"], [x, y])
            self.b_bar.setChecked(False)
        self._marks()

    def set_bar(self, p0, p1, length_um: Optional[float] = None) -> None:
        """Two clicks on the scale bar (left to right) and, if given, its typed length."""
        p0, p1 = [float(v) for v in p0], [float(v) for v in p1]
        if p0[0] > p1[0]:
            p0, p1 = p1, p0
        self.bar.update(p0=p0, p1=p1)
        if length_um is not None:
            self.bar["length_um"] = float(length_um)
        self.scale_mode = "bar"
        self._clear_result()
        self._refresh()

    def _bar_length(self, v) -> None:
        if self._filling:
            return
        if v is None:
            self.bar.pop("length_um", None)
        else:
            self.bar["length_um"] = float(v)
        self._clear_result()
        self._refresh()

    def _um_edited(self, v) -> None:
        if self._filling:
            return
        self.set_um_per_px(v)

    def set_um_per_px(self, v) -> None:
        self.um_per_px = None if v is None else float(v)
        if v is not None:
            self.scale_mode = "given"
        self._clear_result()
        self._refresh()

    def _copies_edited(self, v) -> None:
        if self._filling or v is None:
            return
        self.set_copies(int(v))

    def set_copies(self, n: int) -> None:
        self.copies = max(1, min(8, int(n)))
        self._clear_result()
        self._refresh()

    # ------------------------------------------------------------------ the state on screen
    def _scale_words(self) -> str:
        if self.scale_mode == "bar":
            p0, p1, ln = self.bar.get("p0"), self.bar.get("p1"), self.bar.get("length_um")
            if p0 is None or p1 is None:
                return "Click the scale bar's two ends, then type its label."
            px = math.dist(p0, p1)
            if not ln:
                return f"Bar {px:,.1f} px — type its label."
            return f"Bar {px:,.1f} px = {ln:g} µm → about {ln / px:.4g} µm/px; the design's spacing sets the scale."
        if self.scale_mode == "given":
            return (f"{self.um_per_px:.4g} µm/px typed; the design's spacing sets the scale." if self.um_per_px else
                    "Type the image's µm per pixel.")
        return "The scale is searched; the design's own spacing sets it."

    def missing(self) -> str:
        """What is still needed before Compare can run ("" when nothing)."""
        if self.image is None:
            return "Pick the top view first."
        if self.design() is None:
            return ("No plan on screen: choose a design file." if self.design_mode == "plan" else
                    "Choose the design file that was printed.")
        if self.scale_mode == "bar" and not (self.bar.get("p0") is not None and self.bar.get("p1") is not None
                                             and self.bar.get("length_um")):
            return "Click the scale bar's two ends and type its label first."
        if self.scale_mode == "given" and not self.um_per_px:
            return "Type the image's µm per pixel first."
        return ""

    def _refresh(self) -> None:
        self._filling = True
        try:
            self.design_seg.set_current(self.design_mode)
            self.scale_seg.set_current(self.scale_mode)
            self.bar_len.setValue(self.bar.get("length_um"))
            self.um_f.setValue(self.um_per_px)
            self.copies_f.setValue(self.copies)
        finally:
            self._filling = False
        self.bar_w.setVisible(self.scale_mode == "bar")
        self.um_row.setVisible(self.scale_mode == "given")
        self.b_design.setVisible(self.design_mode == "file")
        if self.image is not None:
            self.image_name.setText(f"{self.image_path.name} — {self.image.width:,} × {self.image.height:,} px")
        if self.design_mode == "plan":
            plan = self.current_plan()
            set_line(self.design_name, f"The plan on screen: {plan.name}, as it is (not sliced again)."
                     if plan is not None else "No plan on screen: slice or generate one, or choose a design file.")
        else:
            set_line(self.design_name, self.design_path.name if self.design_path is not None else
                     "Choose the .lsp that was printed.")
        set_line(self.scale_line, self._scale_words())
        need = self.missing()
        self.b_compare.setEnabled(not need and not self._busy)
        self.b_compare.setToolTip(need or "Registers the design on the image, then lists every feature")
        self.b_cancel.setVisible(self._busy)
        if self._busy:
            self.status.setText("Comparing… (the deposits are found first, then the design is placed on them)")
        elif self.error:
            set_line(self.status, self.error)
        elif self.result is None:
            self.status.setText(need or "Ready: Compare.")
        self.b_save.setEnabled(self.result is not None and self.result.registered and not self._busy)
        self._marks()

    def _marks(self) -> None:
        marks = []
        if self.bar.get("p0") is not None:
            if self.bar.get("p1") is not None:
                marks.append(("line", (tuple(self.bar["p0"]), tuple(self.bar["p1"])),
                              f"scale bar {self.bar['length_um']:g} µm" if self.bar.get("length_um") else "scale bar"))
            else:
                marks.append(("point", tuple(self.bar["p0"]), "bar start"))
        self.canvas.marks = marks
        self.canvas.update()

    def _clear_result(self) -> None:
        if self._busy and self.bg is not None:
            self.bg.cancel(SLOT)
            self._busy = False
        self.result, self.error, self.saved = None, "", None
        self._fill()

    # ------------------------------------------------------------------ run
    def compare(self, *, wait: bool = False) -> bool:
        """Run the comparison in the background (`wait`: here and now — tests, demos).  False when something is
        missing (the status line says what)."""
        need = self.missing()
        if need or self._busy:
            if need:
                self.status.setText(need)
            return False
        args = (self.image, self.design())
        kw = dict(um_per_px=self.um_per_px if self.scale_mode == "given" else None,
                  bar=dict(self.bar) if self.scale_mode == "bar" else None, copies=self.copies)
        self.result, self.error, self.saved = None, "", None
        if wait or self.bg is None:
            try:
                res = run_compare(*args, **kw)
            except Exception as exc:
                self._failed(exc)
                return True
            self._done(res)
            return True
        self._busy = True
        self._fill()
        self._refresh()
        self.bg.submit_job(SLOT, run_compare, *args, on_done=self._done, on_error=self._failed, **kw)
        return True

    def cancel(self) -> None:
        if self._busy and self.bg is not None:
            self.bg.cancel(SLOT)
        self._busy = False
        self.error = "Cancelled: nothing was compared."
        self._refresh()

    def busy(self) -> bool:
        return self._busy

    def _failed(self, exc: BaseException) -> None:
        self._busy = False
        self.result = None
        self.error = f"Not compared: {exc}"
        self._fill()
        self._refresh()

    def _done(self, res) -> None:
        self._busy = False
        self.result = res
        self.error = ""
        self._fill()
        self._refresh()
        self.compared.emit(res)

    # ------------------------------------------------------------------ the result
    def _fill(self) -> None:
        from ..calib_images.overlay import overlay_drawing
        res = self.result
        clear_layout(self.amb_lines)
        clear_layout(self.copy_box)
        self.table.setRowCount(0)
        self._row_data = []
        self.extras_line.setText("")
        self.notes_line.setText("")
        self.notes_line.setToolTip("")
        self.out_banner.hide()
        if res is None:
            self.amb_box.hide()
            self.canvas.overlays = []
            self.canvas.update()
            return
        amb = ambiguity_lines(res)
        for s in amb:
            sl = StatusLine("warn", "", small=True)
            set_line(sl._text, s, rich=True)
            sl.set("warn", sl._text.text())
            self.amb_lines.addWidget(sl)
        self.amb_box.setVisible(bool(amb))
        self.canvas.overlays = [overlay_drawing(res)] if res.registered else []
        self.canvas.update()
        if not res.registered:
            set_line(self.status, "The design was not found in the image — " + (res.notes[-1] if res.notes else ""))
            return
        for s in copy_lines(res):
            sl = StatusLine("info", "", small=True)
            set_line(sl._text, s, rich=True)
            sl.set("info", sl._text.text())
            self.copy_box.addWidget(sl)
        notes = [n for n in res.notes if n]
        if notes:
            set_line(self.notes_line, "Notes: " + "; ".join(notes))
        rows = table_rows(res)
        pal = T.palette(self.theme)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            self._row_data.append(r)
            for c, txt in enumerate(r["cells"]):
                it = QTableWidgetItem(txt)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                tip = "; ".join(x for x in (r["design"], r["note"]) if x)
                if tip:
                    it.setToolTip(tip)
                if r["status"] in ("missing", "merged") and c == 2:
                    it.setForeground(QColor(pal["warn_text"][:7]))
                self.table.setItem(i, c, it)
        ex = [r for r in res.rows if r["kind"] == "extra"]
        inside = [r for r in ex if r["copy"] != ""]
        self.extras_line.setText(f"Extras: {len(inside)} deposit(s) inside a copy's design area, "
                                 f"{len(ex) - len(inside)} outside (in the table, status extra).")
        n_found = sum(1 for r in res.rows if r["kind"] == "feature" and r["status"] == "found")
        self.status.setText(f"{len(res.copies)} copy(ies) registered, {n_found} features found (est.).")

    # ------------------------------------------------------------------ save
    def _save_clicked(self) -> None:
        out = self._pick_folder() if callable(self._pick_folder) else None
        if out is None and not callable(self._pick_folder):
            from PySide6.QtWidgets import QFileDialog
            out = QFileDialog.getExistingDirectory(self, "Folder for the results (not the image's folder)") or None
        if out:
            self.save_to(out)

    def save_to(self, out, *, overwrite: Optional[bool] = None) -> Optional[dict]:
        """overlay.png, differences.csv, summary.txt and provenance.json into `out` — refused for the image's folder
        (or one inside it); an existing differences.csv is replaced only after asking."""
        from ..calib_images.overlay import write_overlay
        res = self.result
        if res is None or not res.registered:
            return None
        why = out_dir_problem(out, self.image_path)
        if why:
            self.out_banner.set("fail", html.escape(why), title="Not saved")
            self.out_banner.show()
            return None
        if (Path(out) / "differences.csv").exists() and overwrite is None:
            ans = "cancel"
            if callable(self._ask):
                ans = self._ask("Replace the results?",
                                f"{Path(out) / 'differences.csv'} exists. Replace it and the files beside it?",
                                [("replace", "Replace"), ("cancel", "Cancel")])
            if ans != "replace":
                return None
            overwrite = True
        try:
            paths = write_overlay(res, out, overwrite=bool(overwrite))
        except (ValueError, FileExistsError, OSError) as exc:
            self.out_banner.set("fail", html.escape(str(exc)), title="Not saved")
            self.out_banner.show()
            return None
        self.saved = paths
        self.out_banner.set("ok", html.escape(f"Saved in {Path(paths['csv']).parent.name}: the picture, the "
                                              "differences, the summary and the provenance."), title="Saved")
        self.out_banner.setToolTip("\n".join(paths.values()))
        self.out_banner.show()
        if self.toast:
            self.toast("ok", f"Saved {Path(paths['csv']).name} and the picture", folder=Path(paths["csv"]).parent)
        return paths

    def retheme(self, theme: str) -> None:
        self.theme = theme
        self.canvas.set_theme(theme)
        self._fill()
        super().retheme(theme)


__all__ = ["COLS", "ComparePrintSheet", "STATUS_WORDS", "ambiguity_lines", "copy_lines", "out_dir_problem",
           "run_compare", "table_rows"]
