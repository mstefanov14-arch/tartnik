"""
ajslice.gui.records_page — print records in the app (v1.1 E GUI) on `ajslice.records`
(docs/RECORDS.md).

* **Settings › Records** — the registry folder, set once: `prints.csv` and `inks.csv` live there (the workspace
  `registry/`).  ajslice never creates either file and never edits a row.
* **Log this print…** (the export banner, the ⋯ menu, the Prints tab) — a form prefilled from the export's pending
  record (`<name>.print_record.json`): every field the app does not know is EMPTY (flows, standoff, temperatures,
  operator, …).  `ink_id` is picked from inks.csv.  The focusing ratio (sheath / carrier) is shown live from the two
  flows, labelled computed, and never stored.  The outcome: pass / fail per feature or per layer band, image paths
  (linked, read only), a photo-calibration result (the folder Calibrate from images wrote), notes.
  *Check the row…* shows the exact row `records.prepare_row` makes and asks; *Append* calls
  `records.append_print(csv, record, confirm=<that answer>)` — ONE row + the outcome sidecar.  A header mismatch, a
  locked or changed file is said in plain words; nothing is written.
* **Prints** — `records.read_prints(csv)` newest first; filter by date / lab_name / ink; open the export folder; CSV of
  the filtered rows to a file you pick (never into the registry folder).
* **Runs** — a run record per print (a filled reference-set or coupon sheet) and a preset fitted across runs
  (`gui/runs_page.py` on `ajslice.runs`); the run records live in their own folder, never in prints.csv.
"""
from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLineEdit, QListWidget, QPlainTextEdit,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import records as R
from . import tokens as T
from .presets_page import FullSheet
from .widgets import (Banner, Button, CollapsibleSection, DataTable, NumberField, RowsModel, label, overline,
                      set_line, split_line, strip_marks)

SP = T.SPACE
K_REGISTRY = "records/registry"
#: the form's fields, in prints.csv order (print_id is assigned when the row is appended; notes = YOUR note)
FORM_FIELDS = tuple(k for k in R.PRINTS_HEADER if k not in ("print_id", "notes"))
#: v1.4 (R19): each hint fits its field (the tooltip says the rest — `column_tip`, `FIELD_TIPS`)
FIELD_HINTS = {"date": "YYYY-MM-DD", "operator": "", "area": "e.g. battery-printing", "purpose": "",
               "ink_id": "from inks.csv",
               "atomizer": "PA / UA", "sheath_flow_sccm": "sccm", "atomizer_flow_sccm": "sccm (carrier)",
               "exhaust_flow_sccm": "sccm (PA only)", "nozzle_diameter_um": "µm", "standoff_mm": "mm",
               "stage_speed_mm_s": "mm/s — what you used", "platen_temp_C": "°C", "ink_bath_temp_C": "°C",
               "ua_drive": "UA only", "layers": "count", "lisp_script": "path (tools/autolisp/…)",
               "printer_program": ".prg name", "compensation": "none / linear / compensated",
               "post_process": "drying / sintering / annealing", "sample_ids": "samples made"}


#: v1.3 fix round (2026-11-07): the form's labels in words; the CSV column (unchanged in prints.csv) is the tooltip
FIELD_LABELS = {"lab_name": "Lab name", "date": "Date", "operator": "Operator", "area": "Area", "purpose": "Purpose",
                "ink_id": "Ink ID", "atomizer": "Atomizer", "sheath_flow_sccm": "Sheath flow (sccm)",
                "atomizer_flow_sccm": "Atomizer flow (sccm)", "exhaust_flow_sccm": "Exhaust flow (sccm)",
                "nozzle_diameter_um": "Nozzle diameter (µm)", "standoff_mm": "Standoff (mm)",
                "stage_speed_mm_s": "Stage speed (mm/s)", "platen_temp_C": "Platen temp (°C)",
                "ink_bath_temp_C": "Ink bath temp (°C)", "ua_drive": "UA drive", "layers": "Layers",
                "lisp_script": "LISP script", "printer_program": "Printer program", "compensation": "Compensation",
                "post_process": "Post-process", "sample_ids": "Sample IDs", "notes": "Notes", "print_id": "Print ID"}


def field_label(k: str) -> str:
    return FIELD_LABELS.get(k, k.replace("_", " ").capitalize())


#: v1.4 (R19): the longer hints — the field's tooltip, not its placeholder
FIELD_TIPS = {"date": "YYYY-MM-DD — the print date (the print_id follows it)",
              "area": "battery-printing / electrochromic / computer-vision",
              "printer_program": "The .prg name on the printer PC"}


def column_tip(k: str) -> str:
    """The label's tooltip: the prints.csv column it fills, + the hint."""
    hint = FIELD_TIPS.get(k) or FIELD_HINTS.get(k, "")
    return f"prints.csv column: {k}" + (f" — {hint}" if hint else "")


def esc(t: Any) -> str:
    return html.escape(str(t), quote=False)


# --------------------------------------------------------------------------- #
# the registry folder (Qt-free helpers)
# --------------------------------------------------------------------------- #
def registry_paths(folder: Optional[str]) -> tuple[Optional[Path], Optional[Path]]:
    """(prints.csv, inks.csv) of a registry folder (a prints.csv path is accepted too); (None, None) when unset."""
    if not folder:
        return None, None
    p = Path(str(folder)).expanduser()
    if p.suffix.lower() == ".csv":
        p = p.parent
    return p / "prints.csv", p / "inks.csv"


def registry_status(folder: Optional[str]) -> tuple[str, str]:
    """(severity, one plain line) about the registry folder: the header check, the row and ink counts."""
    pc, ic = registry_paths(folder)
    if pc is None:
        return "info", "No registry folder yet [MISSING] — pick your workspace's registry/ (prints.csv + inks.csv)."
    if not pc.is_file():
        return "warn", (f"{pc.name} not found in …/{pc.parent.name} — Tartnik appends to an existing prints.csv and "
                        "never creates one.")
    try:
        rows = R.read_prints(pc)
    except R.RecordError as e:
        return "fail", f"prints.csv: {e}"
    ids = R.read_ink_ids(ic)
    inks = "inks.csv missing" if ids is None else f"{len(ids)} ink(s) in inks.csv"
    return "ok", f"prints.csv: header OK, {len(rows)} row(s) · {inks} — read only except one appended row per print."


def newest_first(rows: Sequence[dict]) -> list[dict]:
    def key(r):
        m = R.PRINT_ID_RE.match((r.get("print_id") or "").strip())
        return ((r.get("date") or ""), int(m.group(2)) if m else -1)
    return sorted(rows, key=key, reverse=True)


def filter_rows(rows: Sequence[dict], *, date_from: str = "", date_to: str = "", lab: str = "",
                ink: str = "") -> list[dict]:
    out = []
    for r in rows:
        d = r.get("date") or ""
        if date_from and d < date_from:
            continue
        if date_to and d > date_to:
            continue
        if lab and lab.casefold() not in (r.get("lab_name") or "").casefold():
            continue
        if ink and (r.get("ink_id") or "") != ink:
            continue
        out.append(r)
    return out


def rows_csv(rows: Sequence[dict]) -> bytes:
    """The rows in prints.csv's columns (UTF-8, LF): the analysis copy (the focusing ratio stays out — computed)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(R.PRINTS_HEADER)
    for r in rows:
        w.writerow([r.get(k, "") for k in R.PRINTS_HEADER])
    return buf.getvalue().encode("utf-8")


def in_registry(path: Path, folder: Optional[str]) -> bool:
    pc, _ = registry_paths(folder)
    if pc is None:
        return False
    try:
        return Path(path).resolve().parent == pc.parent.resolve()
    except OSError:
        return False


#: v1.3: the focusing ratio's label says ≤ 6 words; this is its tooltip
FR_TIP = "Sheath / carrier, computed from the two flows for display — never stored (type both flows to see it)."


def fr_text(sheath: str, carrier: str) -> str:
    fr = R.focusing_ratio({"sheath_flow_sccm": sheath, "atomizer_flow_sccm": carrier})
    if fr is None:
        return "Focusing ratio: — · never stored"
    return f"Focusing ratio {fr:.2f} · never stored"


def photo_calibration(folder_or_csv: Path) -> dict:
    """The outcome's photo-calibration entry for the folder Calibrate from images wrote (measurements.csv +
    provenance.json): paths and the csv's SHA-256 (read only)."""
    p = Path(folder_or_csv)
    csv_p = p if p.suffix.lower() == ".csv" else p / "measurements.csv"
    if not csv_p.is_file():
        raise R.RecordError(f"{csv_p}: no measurements.csv there (Calibrate from images › Write the sheet… writes it)")
    out = {"csv": str(csv_p), "sha256": R.sha256_file(csv_p)}
    prov = csv_p.with_name("provenance.json")
    if prov.is_file():
        out["provenance"] = str(prov)
    return out


# --------------------------------------------------------------------------- #
# Settings › Records
# --------------------------------------------------------------------------- #
class RecordsSettings(QObject):
    """Settings › Records: the registry folder (set once; prints.csv + inks.csv) and its state."""

    changed = Signal(str)
    openPrints = Signal()
    openRuns = Signal()

    def __init__(self, prefs, *, pick_folder: Callable[[], Optional[str]], parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.prefs = prefs
        self._pick = pick_folder
        self.section = CollapsibleSection("Records", expanded=False, key="records")
        r = QWidget()
        lay = QVBoxLayout(r)
        lay.setContentsMargins(22, 2, 0, 4)
        lay.setSpacing(4)
        lay.addWidget(label("Registry folder (prints.csv, inks.csv)", "label"))
        self.path = QLineEdit(str(prefs.get(K_REGISTRY, "") or ""))
        self.path.setReadOnly(True)
        self.path.setPlaceholderText("not set [MISSING]")
        self.path.setToolTip("Your workspace's registry/ folder. Tartnik reads inks.csv and appends one row per print "
                             "to prints.csv after you confirm it — never an edit of a row.")
        lay.addWidget(self.path)
        row = QHBoxLayout()
        self.b_pick = Button("Choose…", "secondary", icon_name="folder-open", tooltip="Pick the registry folder")
        self.b_pick.clicked.connect(self.choose)
        self.b_prints = Button("Prints…", "ghost", icon_name="table-2", tooltip="The logged prints (newest first)")
        self.b_prints.clicked.connect(self.openPrints.emit)
        self.b_runs = Button("Runs…", "ghost", icon_name="sliders-horizontal",
                             tooltip="Print runs: add a filled reference or coupon sheet, fit a preset over runs")
        self.b_runs.clicked.connect(self.openRuns.emit)
        row.addWidget(self.b_pick)
        row.addWidget(self.b_prints)
        row.addWidget(self.b_runs)
        row.addStretch(1)
        lay.addLayout(row)
        self.status = label("", "caption", wrap=True)
        lay.addWidget(self.status)
        r.search_text = "records registry prints csv inks log print folder runs fit preset".casefold()
        r.matches = lambda q, w=r: not q or q.casefold() in w.search_text
        self.rows = [r]
        self.section.body.addWidget(r)
        self.refresh()

    def install(self, panel) -> None:
        """Into the settings panel before its closing stretch (searchable), as Settings › App does."""
        lay = panel._body                                   # noqa: SLF001 — the panel's own group list
        lay.insertWidget(max(0, lay.count() - 1), self.section)
        panel._groups["records"] = self.section            # noqa: SLF001
        panel._group_rows["records"] = list(self.rows)     # noqa: SLF001

    def folder(self) -> Optional[str]:
        return self.path.text().strip() or None

    def set_folder(self, folder: Optional[str]) -> None:
        f = str(Path(folder).expanduser().parent if folder and str(folder).lower().endswith(".csv") else
                folder or "")
        self.path.setText(f)
        self.prefs.set(K_REGISTRY, f)
        self.refresh()
        self.changed.emit(f)

    def choose(self) -> None:
        d = self._pick()
        if d:
            self.set_folder(d)

    def prints_csv(self) -> Optional[Path]:
        return registry_paths(self.folder())[0]

    def inks_csv(self) -> Optional[Path]:
        return registry_paths(self.folder())[1]

    def refresh(self) -> None:
        sev, text = registry_status(self.folder())
        set_line(self.status, text)                    # v1.3: one line, no inline marker; all: tooltip
        self.status.setProperty("status", sev)
        self.section.set_summary("set" if self.folder() else "")


# --------------------------------------------------------------------------- #
# the sheet: Log this print · Prints
# --------------------------------------------------------------------------- #
class RecordsSheet(FullSheet):
    logged = Signal(str)                      # the print_id appended

    def __init__(self, host: QWidget, *, registry: Callable[[], Optional[str]], ink_ids: Callable[[], list],
                 current_ink: Callable[[], Optional[str]], open_path: Callable[..., Optional[str]],
                 open_paths: Callable[..., list], pick_folder: Callable[..., Optional[str]],
                 save_path: Callable[..., Optional[str]], reveal: Callable[[Path], None], toast: Callable[..., Any],
                 calib_folder: Callable[[], Optional[str]] = lambda: None,
                 set_registry: Optional[Callable[[], None]] = None, runs: Optional[dict] = None) -> None:
        super().__init__(host, "Print records", width=1180, tall=True,
                         subtitle="Your registry/prints.csv: one row per print, appended after you confirm it.")
        self.subtitle.setToolTip("Rows are never edited. Empty fields stay empty; the focusing ratio is computed.")
        self._registry, self._ink_ids, self._current_ink = registry, ink_ids, current_ink
        self._open_path, self._open_paths, self._pick_folder = open_path, open_paths, pick_folder
        self._save_path, self._reveal, self._toast, self._calib_folder = save_path, reveal, toast, calib_folder
        self._set_registry = set_registry
        self.record: Optional[dict] = None
        self.prepared: Optional[R.Prepared] = None
        self.images: list[str] = []
        self.photo: Optional[dict] = None
        self.last_result: Optional[R.AppendResult] = None
        self.tabs = QTabWidget(self)
        self.body.addWidget(self.tabs, 1)
        self._build_log()
        self._build_prints()
        self.tabs.currentChanged.connect(lambda i: self.refresh_prints() if i == 1 else None)
        # Runs: a run record per print and a preset fitted across runs (gui/runs_page.py; `runs` = its callables)
        from .runs_page import RunsTab
        rk = dict(runs or {})
        rk.setdefault("registry", registry)
        rk.setdefault("open_path", open_path)
        rk.setdefault("pick_folder", pick_folder)
        rk.setdefault("toast", toast)
        rk.setdefault("current_record", lambda: (self.record or {}).get("_path"))
        self.runs = RunsTab(self, **rk)
        self.tabs.addTab(self.runs, "Runs")

    # ------------------------------------------------------------------ paths
    def prints_csv(self) -> Optional[Path]:
        return registry_paths(self._registry())[0]

    # ------------------------------------------------------------------ the Log form
    def _build_log(self) -> None:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 8, 0, 0)
        outer.setSpacing(8)
        self.reg_banner = Banner("info", "")
        self.b_set_registry = Button("Set registry folder…", "secondary", icon_name="folder-open")
        self.b_set_registry.clicked.connect(lambda: (self._set_registry() if self._set_registry else None,
                                                     self._sync_registry()))
        self.reg_banner.add_action(self.b_set_registry)
        self.reg_banner.finish_actions()
        outer.addWidget(self.reg_banner)
        # v1.4 (R08): the record, the form and the outcome wait for the registry folder (they could not be saved
        # without it) — `form_w` is enabled once prints.csv is there
        self.form_w = QWidget()
        fw = QVBoxLayout(self.form_w)
        fw.setContentsMargins(0, 0, 0, 0)
        fw.setSpacing(8)
        outer.addWidget(self.form_w, 1)
        src = QHBoxLayout()
        self.rec_lbl = label("No pending record — Export writes <name>.print_record.json next to the .lsp.", "caption",
                             wrap=True)
        src.addWidget(self.rec_lbl, 1)
        self.b_open_rec = Button("Open pending record…", "secondary", icon_name="file-up",
                                 tooltip="<name>.print_record.json (next to an exported .lsp)")
        self.b_open_rec.clicked.connect(self.open_record_clicked)
        src.addWidget(self.b_open_rec)
        fw.addLayout(src)
        # the form (left) · outcome (right)
        cols = QHBoxLayout()
        cols.setSpacing(18)
        form = QWidget()
        g = QGridLayout(form)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        self.fields: dict[str, Any] = {}
        for i, k in enumerate(FORM_FIELDS):
            if k == "ink_id":
                w = QComboBox()
                w.setEditable(True)
                w.currentTextChanged.connect(lambda _t: self._edited())
            elif k == "atomizer":
                w = QComboBox()
                w.setEditable(True)
                w.addItems(["", "PA", "UA"])
                w.currentTextChanged.connect(lambda _t: self._edited())
            elif k == "compensation":
                w = QComboBox()
                w.addItems(list(R.COMPENSATIONS))
                w.currentTextChanged.connect(lambda _t: self._edited())
            else:
                w = QLineEdit()
                w.setPlaceholderText(FIELD_HINTS.get(k, ""))
                w.textChanged.connect(lambda _t: self._edited())
            w.setToolTip(column_tip(k))
            r, c = divmod(i, 2)
            lab = label(field_label(k), "muted")
            lab.setToolTip(column_tip(k))
            g.addWidget(lab, r, 2 * c)
            g.addWidget(w, r, 2 * c + 1)
            self.fields[k] = w
        n = (len(FORM_FIELDS) + 1) // 2
        self.note = QLineEdit()
        self.note.setPlaceholderText("clogging, overspray, nozzle drift, restarts…")     # v1.4 (R19): fits
        self.note.setToolTip("Your note — Tartnik's own notes follow it in the row.")
        self.note.textChanged.connect(lambda _t: self._edited())
        lab = label(field_label("notes"), "muted")
        lab.setToolTip(column_tip("notes") + " — your note; Tartnik's notes follow it")
        g.addWidget(lab, n, 0)
        g.addWidget(self.note, n, 1, 1, 3)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        left = QVBoxLayout()
        left.addWidget(form)
        self.fr = label(fr_text("", ""), "label", wrap=True)
        self.fr.setToolTip(FR_TIP)
        left.addWidget(self.fr)
        self.problems = label("", "caption", wrap=True)
        self.problems.setProperty("status", "fail")
        left.addWidget(self.problems)
        left.addStretch(1)
        cols.addLayout(left, 3)
        # outcome
        oc = QVBoxLayout()
        oc.setSpacing(6)
        oc.addWidget(overline("Outcome (optional)"))
        self.outcome_tbl = QTableWidget(0, 2)
        self.outcome_tbl.setHorizontalHeaderLabels(["feature or layer band", "result"])
        self.outcome_tbl.horizontalHeader().setStretchLastSection(False)
        self.outcome_tbl.setColumnWidth(0, 230)
        self.outcome_tbl.setColumnWidth(1, 90)
        self.outcome_tbl.verticalHeader().setVisible(False)
        self.outcome_tbl.setMinimumHeight(150)
        oc.addWidget(self.outcome_tbl)
        orow = QHBoxLayout()
        self.b_add_row = Button("Add a row", "ghost", icon_name="plus")
        self.b_add_row.clicked.connect(lambda: self.add_outcome_row("", ""))
        self.n_bands = NumberField(minimum=1, maximum=200, step=1, integer=True, value=4)
        self.n_bands.setFixedWidth(60)
        self.b_bands = Button("Add layer bands", "ghost", icon_name="layers")
        self.b_bands.setToolTip("One row per band of layers (the count on the left) — fill pass / fail per band")
        self.b_bands.clicked.connect(self.add_band_rows)
        self.b_del_row = Button("Remove", "ghost", icon_name="minus")
        self.b_del_row.clicked.connect(self.remove_outcome_row)
        for w in (self.b_add_row, self.n_bands, self.b_bands, self.b_del_row):
            orow.addWidget(w)
        orow.addStretch(1)
        oc.addLayout(orow)
        imgs_lbl = label("Images (linked, read only)", "label")       # v1.3: ≤ 6 words + its tooltip
        imgs_lbl.setToolTip("Linked, read only — Tartnik never copies or changes them.")
        oc.addWidget(imgs_lbl)
        self.img_list = QListWidget()
        self.img_list.setMaximumHeight(90)
        oc.addWidget(self.img_list)
        irow = QHBoxLayout()
        self.b_imgs = Button("Add images…", "ghost", icon_name="image")
        self.b_imgs.clicked.connect(self.add_images_clicked)
        self.b_imgs_clear = Button("Clear", "ghost", icon_name="x")
        self.b_imgs_clear.clicked.connect(lambda: self.set_images([]))
        irow.addWidget(self.b_imgs)
        irow.addWidget(self.b_imgs_clear)
        irow.addStretch(1)
        oc.addLayout(irow)
        prow = QHBoxLayout()
        self.photo_lbl = label("Photo calibration: none attached", "caption", wrap=True)
        prow.addWidget(self.photo_lbl, 1)
        self.b_photo = Button("Attach…", "ghost", icon_name="scan",
                              tooltip="The folder Calibrate from images wrote (measurements.csv + provenance.json)")
        self.b_photo.clicked.connect(self.attach_photo_clicked)
        prow.addWidget(self.b_photo)
        oc.addLayout(prow)
        self.outcome_note = QLineEdit()
        self.outcome_note.setPlaceholderText("outcome notes (e.g. outline lifted at the edge)")
        oc.addWidget(self.outcome_note)
        cols.addLayout(oc, 2)
        fw.addLayout(cols, 1)
        # the confirm step
        self.confirm_box = QFrame()
        self.confirm_box.setProperty("role", "callout")
        self.confirm_box.setProperty("status", "warn")
        cb = QVBoxLayout(self.confirm_box)
        cb.setContentsMargins(12, 10, 12, 10)
        cb.setSpacing(6)
        self.confirm_title = label("", "title", wrap=True)
        cb.addWidget(self.confirm_title)
        self.row_text = QPlainTextEdit()
        self.row_text.setProperty("role", "log")
        self.row_text.setReadOnly(True)
        self.row_text.setMinimumHeight(220)
        cb.addWidget(self.row_text)
        self.confirm_warn = label("", "caption", wrap=True)
        cb.addWidget(self.confirm_warn)
        crow = QHBoxLayout()
        self.b_append = Button("Append this row", "primary", icon_name="check",
                               tooltip="ONE row at the end of prints.csv (+ the outcome sidecar); the rows there are not "
                                       "changed")
        self.b_append.clicked.connect(self.append_clicked)
        self.b_back = Button("Back to form", "secondary", icon_name="chevron-left")
        self.b_back.clicked.connect(self.back)
        crow.addWidget(self.b_append)
        crow.addWidget(self.b_back)
        crow.addStretch(1)
        cb.addLayout(crow)
        self.confirm_box.hide()
        outer.addWidget(self.confirm_box)
        self.result_banner = Banner("ok", "")
        self.result_banner.hide()
        outer.addWidget(self.result_banner)
        foot = QHBoxLayout()
        self.b_check = Button("Check the row…", "primary", icon_name="file-text",
                              tooltip="Shows the exact row that will be appended, then asks")
        self.b_check.clicked.connect(self.check_clicked)
        foot.addWidget(self.b_check)
        foot.addStretch(1)
        outer.addLayout(foot)
        self.tabs.addTab(page, "Log this print")
        self._sync_registry()
        self._sync_buttons()

    def _sync_registry(self) -> None:
        sev, text = registry_status(self._registry())
        clean, _marks = strip_marks(text)                # v1.3: one line; the whole status: tooltip
        self.reg_banner.set(sev, esc(split_line(clean)[0]))
        self.reg_banner.setToolTip(text)
        pc = self.prints_csv()
        ok_reg = pc is not None and pc.is_file()
        self.b_set_registry.setVisible(not ok_reg and self._set_registry is not None)
        self.form_w.setEnabled(ok_reg)                  # v1.4 (R08): one next step — the folder — first
        self.form_w.setToolTip("" if ok_reg else "Set the registry folder first (the button above).")
        for k in ("ink_id",):
            w = self.fields[k]
            cur = w.currentText()
            w.blockSignals(True)
            w.clear()
            w.addItems([""] + list(self._ink_ids() or []))
            w.setCurrentText(cur)
            w.blockSignals(False)

    def _sync_buttons(self) -> None:
        has = self.record is not None
        ok_reg = self.prints_csv() is not None and self.prints_csv().is_file()
        self.b_check.setEnabled(has and ok_reg)
        self.b_check.setToolTip("Shows the exact row that will be appended, then asks" if has and ok_reg else
                                ("Open a pending record first (Export writes one)" if not has else
                                 "Set the registry folder first (Settings › Records)"))

    # ---- filling
    def load_record(self, rec_or_path: Any) -> Optional[dict]:
        """A pending record (dict or `<name>.print_record.json`) → the form; the ink picked in the header fills an
        empty ink_id.  Everything else the record leaves empty stays empty."""
        try:
            rec = R.load_pending(rec_or_path) if not isinstance(rec_or_path, dict) else dict(rec_or_path)
        except R.RecordError as e:
            self.rec_lbl.setText(str(e))
            self._toast("fail", str(e))
            return None
        self.record = rec
        row = rec["row"]
        for k, w in self.fields.items():
            v = str(row.get(k) or "")
            if k == "ink_id" and not v:
                v = self._current_ink() or ""
            if isinstance(w, QComboBox):
                if w.isEditable():
                    w.setCurrentText(v)
                else:
                    i = w.findText(v or "none")
                    w.setCurrentIndex(max(0, i))
            else:
                w.setText(v)
        self.note.setText("")
        self.outcome_tbl.setRowCount(0)
        self.set_images([])
        self.photo = None
        self.photo_lbl.setText("Photo calibration: none attached")
        self.outcome_note.setText("")
        p = rec.get("_path")
        logged = rec.get("logged") or []
        self.rec_lbl.setText(f"Pending record: {Path(p).name if p else '(in memory)'} — {row.get('lab_name')}, "
                             f".lsp {Path(str(row.get('lisp_script') or '')).name}"
                             + (f" · logged before as {', '.join(x.get('print_id', '?') for x in logged)} (each print "
                                "is its own row)" if logged else " · not logged yet"))
        self.rec_lbl.setToolTip(str(p or ""))
        self.back()
        self.result_banner.hide()
        self._sync_registry()
        self._sync_buttons()
        self._edited()
        self.tabs.setCurrentIndex(0)
        return rec

    def open_record_clicked(self) -> None:
        p = self._open_path("A pending print record", "", "Print record (*.print_record.json);;JSON (*.json)")
        if p:
            self.load_record(p)

    def form_values(self) -> dict:
        out = {}
        for k, w in self.fields.items():
            out[k] = (w.currentText() if isinstance(w, QComboBox) else w.text()).strip()
        out["notes"] = self.note.text().strip()
        return out

    def _edited(self) -> None:
        v = self.form_values()
        self.fr.setText(fr_text(v.get("sheath_flow_sccm", ""), v.get("atomizer_flow_sccm", "")))
        probs = [f"{k}: {p}" for k, val in v.items() for p in [R.check_value(k, val)] if p]
        self.problems.setText("; ".join(probs))
        self.problems.setVisible(bool(probs))
        if self.confirm_box.isVisible():
            self.back()                          # an edit after Check: check again (the row shown must be the row)

    # ---- outcome
    def add_outcome_row(self, feature: str, result: str) -> None:
        r = self.outcome_tbl.rowCount()
        self.outcome_tbl.insertRow(r)
        self.outcome_tbl.setItem(r, 0, QTableWidgetItem(feature))
        cb = QComboBox()
        cb.addItems(["", "pass", "fail"])
        cb.setCurrentText(result)
        self.outcome_tbl.setCellWidget(r, 1, cb)

    def add_band_rows(self) -> None:
        n_layers = 0
        try:
            n_layers = int(self.form_values().get("layers") or 0)
        except ValueError:
            n_layers = 0
        n = max(1, int(self.n_bands.value() or 1))
        if n_layers <= 0:
            self.add_outcome_row("whole print", "")
            return
        n = min(n, n_layers)
        step = n_layers / n
        for i in range(n):
            a, b = int(round(i * step)), int(round((i + 1) * step)) - 1
            self.add_outcome_row(f"layers {a}–{b}", "")

    def remove_outcome_row(self) -> None:
        r = self.outcome_tbl.currentRow()
        if r < 0:
            r = self.outcome_tbl.rowCount() - 1
        if r >= 0:
            self.outcome_tbl.removeRow(r)

    def set_images(self, paths: Sequence[str]) -> None:
        self.images = [str(p) for p in paths]
        self.img_list.clear()
        self.img_list.addItems(self.images)

    def add_images_clicked(self) -> None:
        ps = self._open_paths("Images of the print (linked, read only)", "",
                              "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)")
        if ps:
            self.set_images(self.images + [p for p in ps if p not in self.images])

    def attach_photo(self, folder: Any) -> Optional[dict]:
        try:
            self.photo = photo_calibration(Path(folder))
        except R.RecordError as e:
            self.photo = None
            self.photo_lbl.setText(f"Photo calibration: {e}")
            return None
        self.photo_lbl.setText(f"Photo calibration: {self.photo['csv']} (sha256 {self.photo['sha256'][:12]}…)")
        return self.photo

    def attach_photo_clicked(self) -> None:
        d = self._pick_folder("The folder Calibrate from images wrote", self._calib_folder() or "")
        if d:
            self.attach_photo(d)

    def outcome(self) -> Optional[dict]:
        feats = []
        for r in range(self.outcome_tbl.rowCount()):
            it = self.outcome_tbl.item(r, 0)
            name = it.text().strip() if it is not None else ""
            cb = self.outcome_tbl.cellWidget(r, 1)
            res = cb.currentText() if cb is not None else ""
            if name:
                feats.append({"feature": name, "result": res})
        oc = {}
        if feats:
            oc["features"] = feats
        if self.images:
            oc["images"] = list(self.images)
        if self.photo:
            oc["photo_calibration"] = dict(self.photo)
        if self.outcome_note.text().strip():
            oc["notes"] = self.outcome_note.text().strip()
        return oc or None

    # ---- check → confirm → append
    def build_record(self) -> dict:
        """The pending record with the form's values (records.apply_sets: each one checked; empty stays empty)."""
        rec = json.loads(json.dumps({k: v for k, v in self.record.items() if k != "_path"}))
        if self.record.get("_path"):
            rec["_path"] = self.record["_path"]
        R.apply_sets(rec, self.form_values())
        return rec

    def check_clicked(self) -> Optional[R.Prepared]:
        self.result_banner.hide()
        if self.record is None:
            return None
        pc = self.prints_csv()
        try:
            rec = self.build_record()
            oc = self.outcome()
            prep = R.prepare_row(pc, rec, outcome=oc)
        except R.HeaderMismatch as e:
            self._fail("prints.csv's header is not the one Tartnik appends to", str(e))
            return None
        except R.RecordError as e:
            self._fail("The row cannot be made", str(e))
            return None
        self.prepared = prep
        self._rec_built, self._oc_built = rec, oc
        self.confirm_title.setText(f"Append this row to {pc.name}?")         # v1.3: a title ≤ 6 words
        self.confirm_title.setToolTip(f"{len(prep.csv.rows)} row(s) there now — they are not changed.")
        lines = R.row_lines(prep.row)
        if prep.outcome_path is not None:
            lines.append(f"  + outcome sidecar {prep.outcome_path}")
        self.row_text.setPlainText("\n".join(lines))
        self.confirm_warn.setText("\n".join(f"check: {w}" for w in prep.warnings))
        self.confirm_warn.setVisible(bool(prep.warnings))
        self.confirm_box.show()
        self.b_check.hide()
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self.scroll.ensureWidgetVisible(self.confirm_box, 0, 0))
        return prep

    def back(self) -> None:
        self.confirm_box.hide()
        self.b_check.show()
        self.prepared = None

    def append_clicked(self) -> Optional[R.AppendResult]:
        prep = self.prepared
        if prep is None:
            return None
        shown = dict(prep.row)

        def same_row(p: R.Prepared) -> bool:     # the row appended is exactly the row the user saw
            return [p.row.get(k, "") for k in R.PRINTS_HEADER] == [shown.get(k, "") for k in R.PRINTS_HEADER]
        try:
            res = R.append_print(prep.csv.path, self._rec_built, confirm=same_row, outcome=self._oc_built)
        except R.HeaderMismatch as e:
            self._fail("prints.csv's header is not the one Tartnik appends to", str(e))
            return None
        except R.RecordError as e:
            self._fail("Nothing was written", str(e))
            return None
        except OSError as e:
            self._fail("Nothing was written", f"{prep.csv.path} could not be written ({e}) — is it open in Excel?")
            return None
        if res is None:
            self._fail("Nothing was written", "prints.csv changed after the row was shown (the print_id would differ) "
                                              "— check the row again.")
            return None
        try:
            R.mark_logged(self._rec_built, res)
            if self.record is not None and self.record.get("_path"):
                self.record = R.load_pending(self.record["_path"])
        except Exception:
            pass
        self.last_result = res
        self.back()
        self.result_banner.set("ok", esc(f"Logged as {res.print_id} — row {res.rows_before + 1} of {res.csv_path.name}"
                                         + (f"; outcome in {res.outcome_path.name}" if res.outcome_path else "")
                                         + ". The rows before it are unchanged."), title="Logged")
        self.result_banner.show()
        self._toast("ok", f"Logged {res.print_id} in {res.csv_path.name}")
        self.logged.emit(res.print_id)
        self._sync_registry()
        return res

    def _fail(self, title: str, text: str) -> None:
        self.back()
        self.result_banner.set("fail", esc(text + " Nothing was written."), title=title)
        self.result_banner.show()

    # ------------------------------------------------------------------ Prints
    def _build_prints(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)
        self.prints_banner = Banner("info", "")
        lay.addWidget(self.prints_banner)
        f = QHBoxLayout()
        f.setSpacing(8)
        self.f_from = QLineEdit()
        self.f_from.setPlaceholderText("from YYYY-MM-DD")
        self.f_to = QLineEdit()
        self.f_to.setPlaceholderText("to YYYY-MM-DD")
        self.f_lab = QLineEdit()
        self.f_lab.setPlaceholderText("Lab name contains…")         # v1.3 fix round: words, not the column
        self.f_ink = QComboBox()
        for w, wd in ((self.f_from, 160), (self.f_to, 160), (self.f_lab, 220), (self.f_ink, 240)):
            w.setFixedWidth(wd)
            f.addWidget(w)
        for w in (self.f_from, self.f_to, self.f_lab):
            w.textChanged.connect(lambda _t: self.apply_filter())
        self.f_ink.currentIndexChanged.connect(lambda _i: self.apply_filter())
        f.addStretch(1)
        self.count_lbl = label("", "caption")
        f.addWidget(self.count_lbl)
        lay.addLayout(f)
        # v1.3 fix round (2026-11-07): headers in words; each header's tooltip names its prints.csv column
        cols = [("print_id", "Print ID", "mono"), ("date", "Date", "mono"), ("lab_name", "Lab name", "text"),
                ("ink_id", "Ink ID", "mono"), ("operator", "Operator", "text"), ("atomizer", "Atomizer", "text"),
                ("sheath_flow_sccm", "Sheath", "mono"), ("atomizer_flow_sccm", "Carrier", "mono"),
                ("fr", "FR (computed)", "mono"), ("standoff_mm", "Standoff", "mono"),
                ("stage_speed_mm_s", "Speed", "mono"), ("layers", "Layers", "mono"),
                ("lisp_script", "LISP script", "mono"), ("notes", "Notes", "text")]
        tips = {k: f"prints.csv column: {k}" for k, _h, _kind in cols}
        tips["fr"] = "sheath / carrier from the row's flows — computed for display, not a column of prints.csv"
        self.prints_model = RowsModel(cols, tooltips=tips)
        self.prints_table = DataTable(self.prints_model, sortable=True, stretch_col=len(cols) - 1,
                                      initial_sort=(0, Qt.SortOrder.DescendingOrder))   # newest print_id first
        lay.addWidget(self.prints_table, 1)
        b = QHBoxLayout()
        self.b_reveal = Button("Open export folder", "secondary", icon_name="folder-open",
                               tooltip="The folder of the selected row's lisp_script")
        self.b_reveal.clicked.connect(self.reveal_clicked)
        self.b_csv = Button("Export rows (CSV)…", "secondary", icon_name="download",
                            tooltip="The rows on screen, in prints.csv's columns, to a file you pick (never into the "
                                    "registry folder)")
        self.b_csv.clicked.connect(self.export_csv_clicked)
        self.b_log2 = Button("Log this print…", "primary", icon_name="plus")
        self.b_log2.clicked.connect(lambda: self.tabs.setCurrentIndex(0))
        self.b_refresh = Button("Refresh", "ghost", icon_name="refresh-cw")
        self.b_refresh.clicked.connect(self.refresh_prints)
        for w in (self.b_log2, self.b_reveal, self.b_csv, self.b_refresh):
            b.addWidget(w)
        b.addStretch(1)
        lay.addLayout(b)
        self._all_rows: list[dict] = []
        self.shown_rows: list[dict] = []
        self.tabs.addTab(page, "Prints")

    def refresh_prints(self) -> list[dict]:
        pc = self.prints_csv()
        self._all_rows = []
        if pc is None:
            self.prints_banner.set("info", "No registry folder set — Settings › Records.")
        else:
            try:
                rows = R.read_prints(pc)
                self._all_rows = newest_first(rows)
                self.prints_banner.set("ok", esc(f"{len(rows)} print(s) in {Path(pc).name} — read only (newest "
                                                 "first)."))
                self.prints_banner.setToolTip(str(pc))     # v1.3: one line; the full path in the tooltip
            except R.RecordError as e:
                self.prints_banner.set("fail", esc(str(e)))
        for r in self._all_rows:
            fr = R.focusing_ratio(r)
            r["fr"] = f"{fr:.2f}" if fr is not None else ""
        inks = sorted({r.get("ink_id") or "" for r in self._all_rows} - {""})
        cur = self.f_ink.currentData()
        self.f_ink.blockSignals(True)
        self.f_ink.clear()
        self.f_ink.addItem("every ink", "")
        for i in inks:
            self.f_ink.addItem(i, i)
        j = self.f_ink.findData(cur)
        self.f_ink.setCurrentIndex(max(0, j))
        self.f_ink.blockSignals(False)
        return self.apply_filter()

    def apply_filter(self) -> list[dict]:
        self.shown_rows = filter_rows(self._all_rows, date_from=self.f_from.text().strip(),
                                      date_to=self.f_to.text().strip(), lab=self.f_lab.text().strip(),
                                      ink=self.f_ink.currentData() or "")
        self.prints_model.set_rows(self.shown_rows)
        self.count_lbl.setText(f"{len(self.shown_rows)} of {len(self._all_rows)} shown")
        self.b_csv.setEnabled(bool(self.shown_rows))
        self.b_reveal.setEnabled(bool(self.shown_rows))
        return self.shown_rows

    def selected_row(self) -> Optional[dict]:
        idx = self.prints_table.currentIndex()
        if not idx.isValid():
            return self.shown_rows[0] if self.shown_rows else None
        src = self.prints_table._proxy.mapToSource(idx)                # noqa: SLF001
        return self.prints_model.row(src.row())

    def reveal_clicked(self) -> None:
        r = self.selected_row()
        if not r:
            return
        p = Path(str(r.get("lisp_script") or ""))
        if not str(r.get("lisp_script") or "") or not p.parent.is_dir():
            self._toast("warn", f"{r.get('print_id')}: its export folder is not on this computer ({p.parent})")
            return
        self._reveal(p.parent)

    def export_csv_clicked(self) -> Optional[Path]:
        p = self._save_path("Export the rows shown (CSV)", "prints_export.csv", "CSV (*.csv)")
        if not p:
            return None
        return self.export_csv(Path(p))

    def export_csv(self, path: Path) -> Optional[Path]:
        if in_registry(path, self._registry()):
            self._toast("fail", "Not written: pick a file outside the registry folder (prints.csv / inks.csv are "
                                "never written over).")
            return None
        path.write_bytes(rows_csv(self.shown_rows))
        self._toast("ok", f"Wrote {len(self.shown_rows)} row(s) to {path.name}", )
        return path


__all__ = ["RecordsSettings", "RecordsSheet", "registry_paths", "registry_status", "newest_first", "filter_rows",
           "rows_csv", "in_registry", "fr_text", "photo_calibration", "FORM_FIELDS", "K_REGISTRY"]
