"""
ajslice.gui.calib_more — the calibration page's controls for two more inputs (a mixin of `CalibImagesSheet`):

* a TILT VIEW in the several-images flow: a picks file (with a line on what it holds and whose rows to use), or three
  base anchors placed on the image (the page's anchor clicks) and the bases and tips found on it; Measure runs in the
  background and can be cancelled; the result below the image — the tilt with its spread, the scale, the grid's rms —
  and one row per column (rise, lean, their spreads, how the points were had, the confidence; found values unticked);
  the solved grid drawn on the image; the values go into the sheet like every other measurement;
* a HEIGHT EXPORT on its own, in both flows: the file's own sample pitch shown, or a pitch field when the file has none
  (nothing is measured until it is filled), and a line that the instrument's own format is not supported yet.

The work is `ajslice.calib_images` (tilt, heightdata) through `calib_extra`; what the user set lives on each image's
entry (`ImageEntry.tilt`, `ImageEntry.export`) and on the page, like the page's other inputs, and goes into the
provenance.  Every value is the program's own estimate; files are read in place and never changed.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import calib_extra as CX
from . import tokens as T
from .widgets import (Button, CollapsibleSection, NumberField, ParamRow, TagLabel, label, overline, set_line,
                      split_line)

#: the tilt view's table (one row per column measured on it)
TILT_COLS = ("Use", "Feature", "Column", "Rise", "Lean", "Spread", "Points", "Confidence", "Source")
#: how a tilt view's points were had, in words
POINT_WORDS = {"picked": "picked", "detected": "found on the image",
               "picked base, detected tip": "picked base, found tip"}
#: the height exports the page reads (a grid of heights)
DATA_FILTER = "Height data (*.csv *.tsv *.txt *.xlsx);;All files (*)"


def probe_only(path) -> dict:
    """What a height export holds, without its grid (the page keeps this; worker thread)."""
    info = CX.probe_height_export(path)
    info.pop("grid", None)
    return info


def export_preview(path) -> tuple:
    """(the export drawn as an image, what it holds without its grid) — worker thread."""
    info = CX.probe_height_export(path)
    img = CX.preview_image(path, info)
    info.pop("grid", None)
    return img, info


class CalibMoreMixin:
    """The tilt view's and the height export's controls of `CalibImagesSheet` (built into its panel, its several-images
    box and its simple flow by the hooks in `calib_page`)."""

    def _build_more_panel(self) -> None:
        """The panel's sections for a tilt view and for a height export (each shown for its entries only), above the
        scale section."""
        from PySide6.QtWidgets import QCheckBox
        pl = self.pl
        self._picks_cache: dict = {}
        self._cancelled: set = set()
        # ---- tilt view
        self.sec_tilt = CollapsibleSection("Tilt view", expanded=True, key="ci_tilt_view")
        t = self.sec_tilt.body
        cap = label("Heights and leans from the design's grid: picks, or three bases.", "caption", wrap=True)
        cap.setToolTip("A picks file gives each column's base and tip in pixels (the reference route). Without one, "
                       "place three bases under Anchors and Measure: the bases and tips are found on the image and "
                       "shown for review, unticked. The tilt is solved from the grid, never read from a label.")
        t.addWidget(cap)
        tr = QHBoxLayout()
        self.b_picks = Button("Load picks…", "secondary", icon_name="file-text",
                              tooltip="A CSV of picked points: one row per column with its feature id, base x y and "
                                      "tip x y in pixels")
        self.b_picks.clicked.connect(self._picks_clicked)
        tr.addWidget(self.b_picks)
        self.b_picks_clear = Button("Clear", "link", tooltip="Forget the picks file (the anchors stay)")
        self.b_picks_clear.clicked.connect(lambda: self.tilt_set_picks(self.current, None))
        tr.addWidget(self.b_picks_clear)
        tr.addStretch(1)
        t.addLayout(tr)
        self.picks_line = label("", "caption", wrap=True)
        t.addWidget(self.picks_line)
        self.rows_for = QComboBox()
        self.rows_for.activated.connect(lambda _i: self.tilt_set_rows_for(self.current, self.rows_for.currentData()))
        self.rows_for_row = ParamRow("ci_rows_for", "Rows of image", self.rows_for, field_w=190,
                                     help_text="Whose rows of the picks file to use: this image's (by its name), or "
                                               "another image's — a file written for the same picture under another "
                                               "name.")
        t.addWidget(self.rows_for_row)
        self.detect_box = QCheckBox("Also find points on it")
        self.detect_box.setToolTip("Find bases and tips on the image too, beside the picks (how far apart they are "
                                   "goes into the provenance). Found values are shown for review, unticked.")
        self.detect_box.toggled.connect(lambda on: self.tilt_set_detect(self.current, on))
        t.addWidget(self.detect_box)
        # ---- a height export
        self.sec_hd = CollapsibleSection("Height data", expanded=True, key="ci_height_data")
        h = self.sec_hd.body
        self.hd_line = label("", "caption", wrap=True)
        h.addWidget(self.hd_line)
        self.hd_pitch = NumberField(minimum=1e-4, maximum=1e4, step=0.1, decimals=4, unit="µm", optional=True,
                                    placeholder="type it")
        self.hd_pitch.valueEdited.connect(lambda v: self.export_set_pitch(self.current, v))
        self.hd_pitch_row = ParamRow("ci_hd_pitch", "Sample pitch", self.hd_pitch, field_w=130,
                                     help_text="Micrometres per sample of the export, when the file does not say: "
                                               "typed, never guessed. Nothing is measured until it is filled.")
        h.addWidget(self.hd_pitch_row)
        self.hd_note = label(CX.INSTRUMENT_NOTE, "caption", wrap=True)
        h.addWidget(self.hd_note)
        at = pl.indexOf(self.sec_scale)
        pl.insertWidget(at, self.sec_hd)
        pl.insertWidget(at, self.sec_tilt)
        self.sec_tilt.hide()
        self.sec_hd.hide()

    def _build_export_button(self, left) -> None:
        """*Load height data…* under the image list: a height export measured on its own."""
        self.b_add_data = Button("Load height data…", "secondary", icon_name="upload",
                                 tooltip="A height export (a CSV or Excel grid) measured on its own, with the file's "
                                         "own scale; no image needed")
        self.b_add_data.clicked.connect(self._add_data_clicked)
        from .calib_page import PANE_H
        self.list.setFixedHeight(PANE_H - 64)
        left.addWidget(self.b_add_data)

    def _build_tilt_box(self, b) -> None:
        """Below the image: a tilt view's result — the tilt, the scale, the grid's rms, and a row per column."""
        self.tilt_box = QWidget()
        v = QVBoxLayout(self.tilt_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        v.addWidget(overline("Tilt view result"))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.tilt_line = label("", "caption", wrap=True)
        row.addWidget(self.tilt_line, 1)
        self.tilt_tag = TagLabel("", "assumed")
        self.tilt_tag.hide()
        row.addWidget(self.tilt_tag, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(row)
        self.tilt_table = QTableWidget(0, len(TILT_COLS))
        self.tilt_table.setHorizontalHeaderLabels(TILT_COLS)
        self.tilt_table.verticalHeader().setVisible(False)
        self.tilt_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hh = self.tilt_table.horizontalHeader()
        for i in range(len(TILT_COLS)):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch if TILT_COLS[i] == "Spread" else
                                    QHeaderView.ResizeMode.ResizeToContents)
        self.tilt_table.setMinimumHeight(200)
        self.tilt_table.itemChanged.connect(self._tilt_item_changed)
        v.addWidget(self.tilt_table)
        self.tilt_box.hide()
        b.addWidget(self.tilt_box)
        self._tilt_rows: list = []

    def _refresh_more(self, e: Optional[ImageEntry]) -> None:
        """The tilt and height-data sections follow the selected entry (and the sections a tilt view or an export does
        not use are hidden)."""
        if not hasattr(self, "sec_tilt"):
            return
        tilt = e is not None and e.view == "tilt"
        exp = e is not None and e.view == CX.EXPORT_VIEW
        self.sec_tilt.setVisible(tilt)
        self.sec_hd.setVisible(exp)
        self.b_cancel_measure.setVisible(e is not None and id(e) in self._busy)
        if e is not None:
            self.sec_what.setVisible(not exp)
        if tilt or exp:
            for w in (self.sec_scale, self.sec_hm, self.tilt_row):
                w.setVisible(False)
            self.sec_anchor.setVisible(tilt)
            wait_pitch = exp and CX.needs_pitch(e.export, (e.export or {}).get("pitch_typed_um"))
            self.b_measure.setEnabled(id(e) not in self._busy and not wait_pitch)
            self.b_measure.setToolTip("Type the sample pitch first: the file gives none" if wait_pitch else "")
        if tilt:
            self._fill_tilt_section(e)
            res = e.result
            if res is not None and getattr(res, "tilt", None) is not None and not e.error and id(e) not in self._busy:
                ms = res.measurements                    # a tilt view is solved from its grid, not registered
                acc = sum(1 for m in ms if m.is_accepted)
                self.result_line.set("ok", f"{len(ms)} measures: {acc} ticked, {len(ms) - acc} below 0.5 or unticked "
                                           f"· solved from {res.tilt.projection.n_points} bases")
        if exp:
            self._fill_export_section(e)
        if hasattr(self, "tilt_box"):
            self._refresh_tilt_box()

    def _picks_of(self, path) -> list:
        """The picks file's rows (read once per file version)."""
        p = Path(path)
        key = (str(p), p.stat().st_mtime_ns if p.exists() else 0)
        if key not in self._picks_cache:
            self._picks_cache = {key: CX.read_picks_file(p)}
        return self._picks_cache[key]

    def _fill_tilt_section(self, e: ImageEntry) -> None:
        tl = e.tilt
        path = tl.get("picks")
        self.b_picks_clear.setVisible(bool(path))
        names: list = []
        if path:
            try:
                picks = self._picks_of(path)
                line, full = CX.picks_note(picks, e.image.name, tl.get("rows_for"), Path(path).name)
                names = CX.picks_images(picks)
            except (OSError, ValueError) as exc:
                line, full = f"{Path(path).name}: cannot read it", str(exc)
        else:
            line, full = "No picks file: place three bases under Anchors, then Measure.", ""
        set_line(self.picks_line, line)
        self.picks_line.setToolTip(full)
        self.rows_for.clear()
        self.rows_for.addItem("This image, by name", "")
        for n in names:
            self.rows_for.addItem(n, n)
        i = self.rows_for.findData(tl.get("rows_for") or "")
        self.rows_for.setCurrentIndex(max(0, i))
        self.rows_for_row.setVisible(bool(names))
        self.detect_box.setChecked(bool(tl.get("detect")))

    def _fill_export_section(self, e: ImageEntry) -> None:
        ex = e.export or {}
        typed = ex.get("pitch_typed_um")
        set_line(self.hd_line, CX.scale_text(ex, typed) if ex.get("samples") else "")
        self.hd_pitch_row.setVisible(ex.get("pitch_um") is None)
        self.hd_pitch.setValue(typed)

    def _refresh_tilt_box(self) -> None:
        e = self.current
        res = e.result if e is not None else None
        tr = getattr(res, "tilt", None) if res is not None else None
        show = e is not None and e.view == "tilt" and tr is not None
        self.tilt_box.setVisible(show)
        was = self._filling
        self._filling = True
        try:
            if not show:
                self.tilt_table.setRowCount(0)
                self._tilt_rows = []
                return
            set_line(self.tilt_line, CX.tilt_summary(tr), self.tilt_tag)
            self.tilt_line.setToolTip(CX.tilt_details(tr))
            rows = CX.tilt_rows(tr)
            by: dict = {}
            for m in res.measurements:
                by.setdefault(m.feature_id, []).append(m)
            from .calib_page import SOURCE_WORDS
            pal = T.palette(self.theme)
            self.tilt_table.setRowCount(len(rows))
            self._tilt_rows = []
            for r, row in enumerate(rows):
                ms = by.get(row["feature_id"], [])
                self._tilt_rows.append((e, ms))
                use = QTableWidgetItem("")
                use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                on = bool(ms) and all(m.is_accepted for m in ms if m.measure in ("height", "lean"))
                use.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                use.setToolTip("Ticked: its rise and lean go into the sheet" +
                               ("" if row["points"] == "picked" else " — found on the image: review it before ticking"))
                cells = [use, QTableWidgetItem(row["feature_id"]), QTableWidgetItem(row["column"]),
                         QTableWidgetItem(row["rise"]), QTableWidgetItem(row["lean"]), QTableWidgetItem(row["spread"]),
                         QTableWidgetItem(POINT_WORDS.get(row["points"], row["points"])),
                         QTableWidgetItem(f"{row['confidence']:.2f}"), QTableWidgetItem(SOURCE_WORDS["tilt"])]
                for c, it in enumerate(cells):
                    if c:
                        it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    self.tilt_table.setItem(r, c, it)
                if row["notes"]:
                    cells[1].setToolTip("; ".join(row["notes"]))
                if row["confidence"] < self.ci.ACCEPT_CONFIDENCE:
                    for it in cells[1:]:
                        it.setForeground(QColor(pal["warn_text"][:7]))
        finally:
            self._filling = was

    def _tilt_item_changed(self, it: QTableWidgetItem) -> None:
        if self._filling or it.column() != 0 or it.row() >= len(self._tilt_rows):
            return
        e, ms = self._tilt_rows[it.row()]
        on = it.checkState() == Qt.CheckState.Checked
        for m in ms:
            m.accepted = on
            e.edits.setdefault((m.feature_id, m.measure), {})["accepted"] = on
        self.refresh_table()
        self._refresh_panel()

    # ---- a tilt view's inputs (the panel's controls; tests and demos call these too)
    def _picks_clicked(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        if self.current is None:
            return
        f, _ = QFileDialog.getOpenFileName(self, "Picked points of the tilt view", "",
                                           "Picks (*.csv *.txt);;All files (*)")
        if f:
            self.tilt_set_picks(self.current, f)

    def _tilt_changed(self, e: ImageEntry) -> None:
        e.result, e.rings, e.error = None, [], None
        self._refresh_list()
        if e is self.current:
            self._refresh_panel()
        self.refresh_table()

    def tilt_set_picks(self, e: Optional[ImageEntry], path) -> bool:
        """A picks file for a tilt view (read now, to say what it holds); None forgets it."""
        if e is None:
            return False
        if path:
            try:
                self._picks_of(path)
            except (OSError, ValueError) as exc:
                if self.toast:
                    self.toast("fail", f"{Path(path).name}: {exc}")
                e.error = f"Picks: {exc}"
                self._refresh_panel()
                return False
            e.tilt["picks"] = str(Path(path))
        else:
            e.tilt.pop("picks", None)
        e.tilt.pop("rows_for", None)
        self._tilt_changed(e)
        return True

    def tilt_set_rows_for(self, e: Optional[ImageEntry], name) -> None:
        """Whose rows of the picks file this image uses ("" / None: its own, by name)."""
        if self._filling or e is None:
            return
        if name:
            e.tilt["rows_for"] = str(name)
        else:
            e.tilt.pop("rows_for", None)
        self._tilt_changed(e)

    def tilt_set_detect(self, e: Optional[ImageEntry], on: bool) -> None:
        """Also find bases and tips on the image (beside the picks)."""
        if self._filling or e is None:
            return
        e.tilt["detect"] = bool(on)
        self._tilt_changed(e)

    # ---- a height export (the several-images flow)
    def _add_data_clicked(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        f, _ = QFileDialog.getOpenFileName(self, "A height export", "", DATA_FILTER)
        if f:
            self.add_height_data(f)

    def add_height_data(self, path, *, wait: bool = False) -> Optional[ImageEntry]:
        """Add a height export as an entry of its own (read in the background: what it holds, its own scale, a
        preview); it is measured with the file's own pitch, or the pitch typed when the file has none."""
        p = Path(path)
        if any(x.path.resolve() == p.resolve() for x in self.entries):
            return None
        if wait or self.bg is None:
            try:
                got = export_preview(p)
            except Exception as exc:
                self._export_failed(p, exc)
                return None
            return self._export_loaded(p, got)
        self.status.setText(f"Reading {p.name}…")
        self.bg.submit(f"calib_data_{p}", export_preview, p, on_done=lambda got, p=p: self._export_loaded(p, got),
                       on_error=lambda exc, p=p: self._export_failed(p, exc))
        return None

    def _export_failed(self, p: Path, exc: BaseException) -> None:
        msg = f"{p.name}: cannot read it as height data ({exc.__class__.__name__}: {exc})"
        if self.toast:
            self.toast("fail", msg)
        self.status.setText(split_line(msg)[0])

    def _export_loaded(self, p: Path, got) -> Optional[ImageEntry]:
        from .calib_page import ImageEntry
        img, probe = got
        if any(x.path.resolve() == p.resolve() for x in self.entries):
            return None
        e = ImageEntry(path=p, image=img, view=CX.EXPORT_VIEW, export=probe)
        e.confirmed = {"view": True, "rows": False, "features": True}
        e.corrections.append({"field": "view", "proposed": None, "was": None, "set": CX.EXPORT_VIEW,
                              "by": "user (loaded as height data)",
                              "at": _dt.datetime.now().isoformat(timespec="seconds")})
        self.entries.append(e)
        self._refresh_list()
        self.list.setCurrentRow(self.entries.index(e))
        self._update_footer()
        self.set_mode("advanced")
        return e

    def export_set_pitch(self, e: Optional[ImageEntry], v) -> None:
        """The pitch typed for an export whose file gives none (µm per sample)."""
        if self._filling or e is None or e.export is None:
            return
        e.export["pitch_typed_um"] = None if v is None else float(v)
        self._tilt_changed(e)

    # ---- measuring: what is missing, the worker with Cancel
    def not_measurable(self, e: ImageEntry) -> str:
        """Why an entry cannot be measured yet ("" when it can)."""
        if e.view == CX.EXPORT_VIEW and CX.needs_pitch(e.export, (e.export or {}).get("pitch_typed_um")):
            return "Type the sample pitch first: the file gives none (a scale is never guessed)."
        if self.fm is not None and self.fm.kind == "columns" and e.view != "tilt":
            return "This design's drop columns are measured on tilt views only: set the view to Tilt view."
        return ""

    def _measure_in_background(self, e: ImageEntry, fm) -> None:
        """Measure a copy of the entry on the worker (Cancel drops it; the entry is changed only when it arrives)."""
        import copy
        from .calib_page import measure_entry
        self._cancelled.discard(id(e))

        def job(e=e, fm=fm):
            e2 = copy.copy(e)
            measure_entry(e2, fm)
            return e2
        submit = getattr(self.bg, "submit_job", None) or self.bg.submit
        submit(f"calib_{id(e)}", job, on_done=lambda e2, e=e: self._took(e, e2),
               on_error=lambda exc, e=e: self._measure_failed(e, exc))

    def _took(self, e: ImageEntry, e2: ImageEntry) -> None:
        if id(e) in self._cancelled:
            self._cancelled.discard(id(e))
            return
        new_img = e2.image is not e.image
        e.result, e.rings, e.error, e.image = e2.result, e2.rings, e2.error, e2.image
        if new_img and e is self.current:
            self.canvas.set_image(e.image.pixels)
        self._measured(e)

    def cancel_measure(self, e: Optional[ImageEntry]) -> None:
        """Stop measuring an entry: nothing of that run is kept."""
        if e is None or id(e) not in self._busy:
            return
        if self.bg is not None and hasattr(self.bg, "cancel"):
            self.bg.cancel(f"calib_{id(e)}")
        self._cancelled.add(id(e))
        e.result, e.error = None, "Cancelled: not measured."
        self._measured(e)

    # ---- a height export on its own (the simple flow)
    def _build_one_export(self, v) -> None:
        """Under the height-data button: what the export holds and its scale, the pitch when the file gives none, and
        the line on the instrument's own format."""
        self.one_data_info: Optional[dict] = None
        self.one_pitch_typed: Optional[float] = None
        self.one_export_box = QWidget()
        row = QHBoxLayout(self.one_export_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.one_export_line = label("", "caption", wrap=True)
        row.addWidget(self.one_export_line, 1)
        self.one_pitch = NumberField(minimum=1e-4, maximum=1e4, step=0.1, decimals=4, unit="µm", optional=True,
                                     placeholder="type it")
        self.one_pitch.valueEdited.connect(self._one_pitch_edited)
        self.one_pitch_row = ParamRow("ci_one_pitch", "Sample pitch", self.one_pitch, field_w=130,
                                      help_text="Micrometres per sample of the export, when the file does not say: "
                                                "typed, never guessed. Nothing is measured until it is filled.")
        row.addWidget(self.one_pitch_row, 0)
        v.addWidget(self.one_export_box)
        self.one_instrument = label(CX.INSTRUMENT_NOTE, "caption", wrap=True)
        v.addWidget(self.one_instrument)
        self.one_export_box.hide()
        self.one_instrument.hide()

    def one_probe_data(self, *, wait: bool = False) -> None:
        """Read what the height export holds (its size, its own pitch or none) — in the background."""
        self.one_data_info = None
        p = self.one_data
        if p is None:
            self._one_export_refresh()
            return
        if wait or self.bg is None:
            try:
                info = probe_only(p)
            except Exception as exc:
                self._one_probe_failed(p, exc)
                return
            self._one_probed(p, info)
            return
        self.one_export_box.setVisible(self.one_path is None)
        self.one_export_line.setText(f"Reading {p.name}…")
        self.bg.submit("calib_one_probe", probe_only, p, on_done=lambda info, p=p: self._one_probed(p, info),
                       on_error=lambda exc, p=p: self._one_probe_failed(p, exc))

    def _one_probed(self, p: Path, info: dict) -> None:
        if p != self.one_data:
            return                                        # another file was chosen meanwhile
        self.one_data_info = info
        self._one_export_refresh()

    def _one_probe_failed(self, p: Path, exc: BaseException) -> None:
        if p != self.one_data:
            return
        self.one_data_info = None
        self.one_export_box.setVisible(True)
        self.one_pitch_row.hide()
        set_line(self.one_export_line, f"{p.name}: cannot read it as height data ({exc})")

    def _one_pitch_edited(self, v) -> None:
        if self._filling:
            return
        self.one_set_pitch(v)

    def one_set_pitch(self, v) -> None:
        """The pitch typed for an export whose file gives none (µm per sample); the result is cleared."""
        self.one_pitch_typed = None if v is None else float(v)
        self.one_result, self.one_written = None, None
        self._one_fill()
        self._one_export_refresh()

    def _one_export_refresh(self, *, status: bool = True) -> None:
        has = self.one_data is not None
        self.one_instrument.setVisible(has)
        alone = has and self.one_path is None
        self.one_export_box.setVisible(alone)
        info = self.one_data_info
        if not alone or info is None:
            return
        set_line(self.one_export_line, "On its own: " + CX.scale_text(info, self.one_pitch_typed))
        self.one_pitch_row.setVisible(info.get("pitch_um") is None)
        self._filling = True
        try:
            self.one_pitch.setValue(self.one_pitch_typed)
        finally:
            self._filling = False
        if status:
            self.one_status.setText("Type the sample pitch: the file gives none (a scale is never guessed)."
                                    if CX.needs_pitch(info, self.one_pitch_typed) else
                                    "Height data on its own, with its own scale: Measure.")

    def one_measure_export(self, *, wait: bool = False) -> None:
        """Measure the height export on its own (`wait`: synchronously — tests, demos): nothing until its scale is
        known (the file's own, or the pitch typed)."""
        fm = self.one_features()
        if fm is None:
            self.one_error = "The one-image flow needs today's coupon or a coupon .lsp (not the joint coupon)."
            self.one_status.setText(self.one_error)
            return
        info = self.one_data_info
        if info is None:
            self.one_error = "The height data is still being read (or could not be read): wait, or load it again."
            self.one_status.setText(self.one_error)
            return
        if CX.needs_pitch(info, self.one_pitch_typed):
            self.one_error = "Type the sample pitch first: the file gives none (a scale is never guessed)."
            self.one_status.setText(self.one_error)
            return
        self.one_error = ""
        path, kw = self.one_data, dict(probe=info, typed_um=self.one_pitch_typed)
        if wait or self.bg is None:
            try:
                res = CX.one_export_result(path, fm, **kw)
            except Exception as exc:
                self._one_failed(exc)
                return
            self._one_done(res)
            return
        self._one_busy = True
        self.one_measure.setEnabled(False)
        self.one_status.setText("Measuring the height data… (the design is located first, then every feature)")
        self.bg.submit("calib_one", lambda: CX.one_export_result(path, fm, **kw), on_done=self._one_done,
                       on_error=self._one_failed)


__all__ = ["CalibMoreMixin", "DATA_FILTER", "POINT_WORDS", "TILT_COLS", "export_preview", "probe_only"]
