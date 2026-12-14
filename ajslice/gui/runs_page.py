"""
ajslice.gui.runs_page — Print records › Runs: a run record per print and a preset fitted across runs, in the app, on
`ajslice.runs` (Qt-free; the command line's `runs store | list | fit` run the same functions).

* **Add run** — a filled reference-set or coupon sheet (CSV), the print's date (typed, never read from the clock), the
  ink (an id of the ink records), the stage speed (prefilled from a linked print record when it holds one), notes →
  `runs.make_run` → `runs.store` into the runs folder: the registry folder's `runs` subfolder by default, or a folder
  the user chose (kept in the preferences).  The print table (`prints.csv`) is never written here.
* **Runs** — `runs.list_runs` of that folder: date, ink, speed, design, growth per feature type (typical, low–high),
  bead width by layers; filters by ink and by speed; several runs selected (none: every run shown) → *Fit preset*.
* **Fit preset** — `runs.preset_over_runs` off the GUI thread (the window's background pool): typical and range per
  type, which runs; runs of different inks or speeds are refused, said in words, with *Pool anyway*; *Save preset*
  → the user presets through the preset library's own save (a new version, never over one); the preset's
  calibration block records the runs.

A value not given stays empty; nothing here is a typical value.  Every number shown is the fit's (est.).
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QGridLayout, QHBoxLayout, QLineEdit, QPlainTextEdit,
                               QScrollArea, QVBoxLayout, QWidget)

from .. import runs as RU
from . import tokens as T
from .widgets import Banner, Button, Card, DataTable, NumberField, RowsModel, label, split_line

SP = T.SPACE
#: the preferences key of a runs folder the user chose (none: the registry folder's `runs` subfolder)
K_RUNS = "records/runs"
#: the registry folder's subfolder that holds the run records by default
RUNS_SUBFOLDER = "runs"
#: the temporary id the fitted entry is made under (the saved preset gets the typed name's next version)
FIT_ID = "runs-fit"
#: the feature types of a fit, in the order shown: (type, words, per)
TYPES = (("pillar", "Pillars", "drop"), ("wall", "Walls", "layer"), ("pad", "Pads", "layer"))
LAYER_FROM_ITEMS = (("pillars", "Pillars"), ("walls", "Walls"), ("pads", "Pads"))


# --------------------------------------------------------------------------- #
# Qt-free helpers
# --------------------------------------------------------------------------- #
def runs_folder(registry: Optional[str], chosen: Optional[str]) -> Optional[Path]:
    """The folder of run records: the one the user chose, else the registry folder's `runs` subfolder; None when
    neither is set."""
    if chosen:
        return Path(str(chosen)).expanduser()
    if registry:
        p = Path(str(registry)).expanduser()
        if p.suffix.lower() == ".csv":
            p = p.parent
        return p / RUNS_SUBFOLDER
    return None


_FLAG_PAREN = re.compile(r"\s*\([^()]*(?<![\w-])--[a-z][^()]*\)")
_FLAG = re.compile(r"(?<![\w-])--([a-z][a-z-]*)")


def plain_error(text: str) -> str:
    """A message of `ajslice.runs` in the app's words: a parenthesis that names a command-line flag is left out, a
    flag left in a sentence becomes its words ('--pool-inks' → 'pool inks')."""
    s = _FLAG_PAREN.sub("", str(text or ""))
    s = _FLAG.sub(lambda m: m.group(1).replace("-", " "), s)
    s = s.strip()
    return (s[:1].upper() + s[1:]) if s else s


def _esc(text: str) -> str:
    return html.escape(str(text), quote=False)


def say(banner: Banner, sev: str, text: str, tip: str = "") -> None:
    """A banner's one line (≤ 100 characters, `split_line`); the whole text, or `tip`, in its tooltip."""
    head, rest = split_line(text)
    banner.set(sev, _esc(head))
    banner.setToolTip(tip or (text if rest else ""))
    banner.show()


def speed_text(v: Any) -> str:
    return "not recorded" if v is None else f"{float(v):g} mm/s"


def _growth_cell(g: Optional[dict]) -> str:
    if not g or g.get("typical") is None:
        return ""
    lo, hi = g.get("low"), g.get("high")
    spread = lo is not None and hi is not None and (lo != g["typical"] or hi != g["typical"])
    rng = f" ({lo:g}–{hi:g})" if spread else ""
    return f"{g['typical']:g}{rng}"


def run_row(run: dict) -> dict:
    """One run as a row of the list: id, date, ink, speed, design, growth per type (typical (low–high), µm per drop
    for pillars, per layer otherwise), bead width by layers, kind."""
    fit = run.get("fit") or {}
    g = fit.get("growth_um") or {}
    bw = fit.get("bead_width_um") or {}
    return {"run_id": run["run_id"], "date": run.get("date") or "", "ink": run.get("ink_id") or "",
            "speed": "" if run.get("stage_speed_mm_s") is None else f"{float(run['stage_speed_mm_s']):g}",
            "design": (run.get("design") or {}).get("file") or "",
            "pillar": _growth_cell(g.get("pillar")), "wall": _growth_cell(g.get("wall")),
            "pad": _growth_cell(g.get("pad")),
            "bead": "; ".join(f"{float(w):g} at {n}" for n, w in bw.items()),
            "kind": str(run.get("kind") or "") + (" · synthetic" if run.get("is_synthetic") else "")}


def filter_runs(runs: Sequence[dict], *, ink: Optional[str] = None, speed: Optional[str] = None) -> list[dict]:
    """The runs of one ink id ('' = not recorded; None = every ink) and one speed (`speed_text`; None = every)."""
    out = []
    for r in runs:
        if ink is not None and str(r.get("ink_id") or "") != ink:
            continue
        if speed is not None and speed_text(r.get("stage_speed_mm_s")) != speed:
            continue
        out.append(r)
    return out


def pool_refusal(runs: Sequence[dict]) -> Optional[dict]:
    """Whether `runs` are refused together unless pooled (`runs.check_pool`): {"inks", "speeds" (bool: what must be
    pooled), "text" (one plain line), "tip" (the runs' inks and speeds)}; None when they fit together."""
    need_inks = need_speeds = False
    try:
        RU.check_pool(list(runs), pool_inks=False, pool_speeds=True)
    except RU.PoolError:
        need_inks = True
    try:
        RU.check_pool(list(runs), pool_inks=True, pool_speeds=False)
    except RU.PoolError:
        need_speeds = True
    if not (need_inks or need_speeds):
        return None
    what = ("of one recorded ink and speed" if need_inks and need_speeds else
            "of one recorded ink" if need_inks else "at one recorded stage speed")
    text = f"These runs are not {what}: they are fitted together only if pooled."
    tip = "\n".join(f"{r['run_id']}: ink {r.get('ink_id') or 'not recorded'}, "
                    f"{speed_text(r.get('stage_speed_mm_s'))}" for r in runs)
    return {"inks": need_inks, "speeds": need_speeds, "text": text,
            "tip": tip + "\n\nPool anyway fits them together; the preset then says which were pooled."}


def fit_runs(runs: Sequence[dict], base: Any, *, layer_from: str = "pillars", pool_inks: bool = False,
             pool_speeds: bool = False, table_path: Optional[str] = None) -> dict:
    """The fit across `runs` (worker thread): `runs.preset_over_runs` under `FIT_ID` → {"entry" (the fitted preset
    entry), "rows" (per type: typical, low, high, points, runs), "bead" (per layer count: mean, runs), "lines" (the
    fit's lines), "notes" (pooling), "ids", "base", "layer_from", "synthetic"}.  Raises `runs.RunError` /
    `runs.PoolError` as the command line's fit does."""
    runs = [dict(r) for r in runs]
    table, acr, notes = RU.preset_over_runs(runs, base, preset_id=FIT_ID, layer_from=layer_from, pool_inks=pool_inks,
                                            pool_speeds=pool_speeds, table_path=table_path)
    rows = []
    for kind, words, per in TYPES:
        g = acr["ranges"].get(kind)
        if g is None:
            continue
        ids = sorted({str(p[0]).split(":", 1)[0] for p in g.points})
        rows.append({"type": words, "per": f"µm per {per}", "typical": round(g.typical, 3), "low": round(g.low, 3),
                     "high": round(g.high, 3), "points": int(g.n_points), "runs": ", ".join(ids),
                     "_tip_runs": "\n".join(ids)})
    bead = [{"layers": int(n), "mean": float(w), "runs": ", ".join(i)} for n, (w, i) in acr["bead_width"].items()]
    return {"entry": table["presets"][FIT_ID], "rows": rows, "bead": bead,
            "lines": RU.fit_lines(runs, acr) + [f"pooled — {n}" for n in notes], "notes": list(notes),
            "ids": [r["run_id"] for r in runs], "base": base, "layer_from": layer_from,
            "synthetic": any(r.get("is_synthetic") for r in runs)}


def runs_source(runs: Sequence[dict]) -> dict:
    """The saved preset's source record: the runs it was fitted over and one SHA-256 of their records (so the same
    runs fitted again are found, not saved twice)."""
    canon = json.dumps([dict(r) for r in sorted(runs, key=lambda r: r["run_id"])], sort_keys=True, ensure_ascii=False,
                       default=str)
    return {"kind": "print runs", "runs": [r["run_id"] for r in runs],
            "sha256": hashlib.sha256(canon.encode("utf-8")).hexdigest()}


# --------------------------------------------------------------------------- #
# the tab
# --------------------------------------------------------------------------- #
class RunsTab(QWidget):
    """Print records › Runs.  Every callable is optional (a tab made alone in a test has none)."""

    RUN_COLUMNS = [("run_id", "Run", "mono"), ("date", "Date", "mono"), ("ink", "Ink", "mono"),
                   ("speed", "Speed (mm/s)", "mono"), ("design", "Design", "mono"),
                   ("pillar", "Pillars (µm/drop)", "mono"), ("wall", "Walls (µm/layer)", "mono"),
                   ("pad", "Pads (µm/layer)", "mono"), ("bead", "Bead width (µm)", "mono"), ("kind", "Kind", "text")]
    FIT_COLUMNS = [("type", "Feature type", "text"), ("typical", "Typical (µm)", "num"), ("low", "Low (µm)", "num"),
                   ("high", "High (µm)", "num"), ("per", "Per", "text"), ("points", "Points", "int"),
                   ("runs", "Runs", "mono")]

    def __init__(self, parent: Optional[QWidget] = None, *, registry: Callable[[], Optional[str]] = lambda: None,
                 prefs: Any = None, inks: Callable[[], list] = list, presets: Callable[[], list] = list,
                 current_preset: Callable[[], Any] = lambda: None,
                 fit_table_source: Callable[[], Optional[Path]] = lambda: None,
                 save_fit: Optional[Callable[..., Any]] = None, bg: Any = None,
                 open_path: Callable[..., Optional[str]] = lambda *a: None,
                 pick_folder: Callable[..., Optional[str]] = lambda *a: None,
                 toast: Callable[..., Any] = lambda *a, **k: None,
                 current_record: Callable[[], Optional[str]] = lambda: None) -> None:
        super().__init__(parent)
        self._registry, self._prefs, self._inks, self._presets = registry, prefs, inks, presets
        self._current_preset, self._fit_table_source, self._save_fit, self._bg = (current_preset, fit_table_source,
                                                                                  save_fit, bg)
        self._open_path, self._pick_folder, self._toast, self._current_record = (open_path, pick_folder, toast,
                                                                                 current_record)
        self.sheet_path: Optional[str] = None
        self.sheet_labels: list[str] = []
        self.record_path: Optional[str] = None
        self.all_runs: list[dict] = []
        self.shown_runs: list[dict] = []
        self.fit: Optional[dict] = None
        self.fit_runs_used: list[dict] = []
        self.refusal: Optional[dict] = None
        self.fit_error: Optional[str] = None
        self.last_stored: Optional[Path] = None
        self.last_saved = None
        self._fit_busy = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 8, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 8, 8)
        lay.setSpacing(SP["md"])
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)
        self._build_folder(lay)
        self._build_add(lay)
        self._build_list(lay)
        self._build_fit(lay)
        lay.addStretch(1)
        self.sync_folder()

    # ------------------------------------------------------------------ the folder
    def _build_folder(self, lay) -> None:
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(label("Runs folder", "label"))
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        self.folder_edit.setPlaceholderText("not set — choose one, or set the registry folder")
        self.folder_edit.setToolTip("Where the run records are kept: one file per print run. By default the registry "
                                    "folder's runs subfolder; the print table is never written here.")
        row.addWidget(self.folder_edit, 1)
        self.b_folder = Button("Choose…", "secondary", icon_name="folder-open",
                               tooltip="Pick the folder of run records (remembered on this computer)")
        self.b_folder.clicked.connect(self.choose_folder)
        row.addWidget(self.b_folder)
        lay.addLayout(row)
        self.folder_banner = Banner("info", "")
        lay.addWidget(self.folder_banner)

    def chosen_folder(self) -> Optional[str]:
        if self._prefs is None:
            return getattr(self, "_chosen", None)
        return str(self._prefs.get(K_RUNS, "") or "") or None

    def folder(self) -> Optional[Path]:
        return runs_folder(self._registry(), self.chosen_folder())

    def set_folder(self, folder: Optional[str]) -> None:
        f = str(folder or "")
        if self._prefs is not None:
            self._prefs.set(K_RUNS, f)
        else:
            self._chosen = f or None
        self.sync_folder()

    def choose_folder(self) -> None:
        d = self._pick_folder("The folder of run records", str(self.folder() or ""))
        if d:
            self.set_folder(d)

    def sync_folder(self) -> None:
        """The folder line and its banner, then the list."""
        self.refresh()

    def _say_folder(self) -> None:
        f = self.folder()
        self.folder_edit.setText(str(f) if f else "")
        if f is None:
            say(self.folder_banner, "info",
                "No runs folder yet — choose one, or set the registry folder in Settings.")
        elif not f.is_dir():
            say(self.folder_banner, "info", "The runs folder is made when the first run is added.", str(f))
        else:
            say(self.folder_banner, "ok", "Run records are read from this folder; the print table is never written.",
                str(f))

    # ------------------------------------------------------------------ Add run
    def _build_add(self, lay) -> None:
        card = Card("Add run")
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(6)
        r = 0

        def put(text: str, w, tip: str = "", extra=None) -> None:
            nonlocal r
            lb = label(text, "label")
            lb.setToolTip(tip)
            w.setToolTip(tip)
            g.addWidget(lb, r, 0)
            if extra is None:
                g.addWidget(w, r, 1, 1, 2)
            else:
                g.addWidget(w, r, 1)
                g.addWidget(extra, r, 2)
            r += 1
        self.sheet_edit = QLineEdit()
        self.sheet_edit.setReadOnly(True)
        self.sheet_edit.setPlaceholderText("a filled reference or coupon sheet")
        self.b_sheet = Button("Choose…", "secondary", icon_name="file-text",
                              tooltip="The filled measurement sheet of this print (CSV)")
        self.b_sheet.clicked.connect(self.choose_sheet)
        put("Filled sheet (CSV)", self.sheet_edit, "The reference set's measurement sheet written beside the export, "
            "or a calibration coupon's sheet, with the measured values filled in.", self.b_sheet)
        self.file_combo = QComboBox()
        self.file_lbl = label("File printed", "label")
        self.file_combo.setToolTip("The sheet holds the reference sets of several files: the one this run printed.")
        self.file_lbl.setToolTip(self.file_combo.toolTip())
        g.addWidget(self.file_lbl, r, 0)
        g.addWidget(self.file_combo, r, 1, 1, 2)
        r += 1
        self.date_edit = QLineEdit()
        self.date_edit.setPlaceholderText("YYYY-MM-DD")
        put("Print date", self.date_edit, "The day of the print, typed (blank: not recorded).")
        self.ink_combo = QComboBox()
        put("Ink", self.ink_combo, "An ink of your ink records (Presets & inks › Inks). Runs of different inks are "
            "fitted together only if you pool them.")
        self.speed = NumberField(minimum=0.0001, maximum=100.0, step=0.05, decimals=4, optional=True, unit="mm/s",
                                 placeholder="not recorded")
        put("Stage speed", self.speed, "The stage speed of this print (blank: not recorded). Prefilled from a linked "
            "print record that holds it.")
        self.record_edit = QLineEdit()
        self.record_edit.setReadOnly(True)
        self.record_edit.setPlaceholderText("optional")
        self.b_record = Button("Link…", "secondary", icon_name="file-text",
                               tooltip="The export's pending print record: its stage speed and ink fill empty fields")
        self.b_record.clicked.connect(self.choose_record)
        put("Print record", self.record_edit, "The pending print record the export wrote next to the .lsp (optional).",
            self.b_record)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("automatic: date, design, file")
        put("Run name", self.name_edit, "Letters, digits, '.', '_' and '-'. Blank: made from the date, the design and "
            "the file.")
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("optional")
        put("Notes", self.notes_edit, "Free notes kept with the run.")
        card.body.addLayout(g)
        brow = QHBoxLayout()
        self.b_add = Button("Add run", "primary", icon_name="plus",
                            tooltip="Store this run in the runs folder (one file; the print table is not written)")
        self.b_add.clicked.connect(self.add_clicked)
        brow.addWidget(self.b_add)
        brow.addStretch(1)
        card.body.addLayout(brow)
        self.add_banner = Banner("info", "")
        self.add_banner.hide()
        card.body.addWidget(self.add_banner)
        lay.addWidget(card)
        self._set_labels([])
        self.sync_inks()

    def sync_inks(self) -> None:
        cur = self.ink_combo.currentData()
        self.ink_combo.blockSignals(True)
        self.ink_combo.clear()
        self.ink_combo.addItem("not recorded", "")
        try:
            ids = list(self._inks() or [])
        except Exception:
            ids = []
        for i in ids:
            self.ink_combo.addItem(str(i), str(i))
        j = self.ink_combo.findData(cur)
        self.ink_combo.setCurrentIndex(max(0, j))
        self.ink_combo.blockSignals(False)

    def _set_labels(self, labels: Sequence[str]) -> None:
        self.sheet_labels = list(labels)
        self.file_combo.clear()
        for lab in labels:
            self.file_combo.addItem("Whole design" if lab == "" else f"File {lab}", lab)
        many = len(labels) > 1
        self.file_combo.setVisible(many)
        self.file_lbl.setVisible(many)

    def choose_sheet(self) -> None:
        p = self._open_path("A filled measurement sheet", str(self.folder() or ""), "CSV (*.csv)")
        if p:
            self.set_sheet(p)

    def set_sheet(self, path: str) -> bool:
        """The filled sheet of this run: read once to say what it holds (and, for several files, which one)."""
        self.sheet_path = str(path)
        self.sheet_edit.setText(str(path))
        try:
            rows = RU.read_rows(path)
            kind = RU.sheet_kind(rows)
            labels = RU.file_labels(rows) if kind == "reference set" else []
        except RU.RunError as e:
            self._set_labels([])
            self._say_add("fail", plain_error(str(e)))
            return False
        self._set_labels(labels)
        n = sum(1 for r in rows if str(r.get("measured") or "").strip())
        self._say_add("info", f"A {kind} sheet: {len(rows)} rows, {n} with a measured value.")
        return True

    def choose_record(self) -> None:
        p = self._open_path("The export's pending print record", "",
                            "Print record (*.print_record.json);;JSON (*.json)")
        if p:
            self.link_record(p)

    def link_record(self, path: Optional[str]) -> Optional[dict]:
        """A pending print record linked to the run: its stage speed and ink fill the fields that are still empty."""
        if not path:
            self.record_path = None
            self.record_edit.setText("")
            return None
        from ..records import RecordError, load_pending
        try:
            rec = load_pending(path)
        except RecordError as e:
            self._say_add("fail", plain_error(str(e)))
            return None
        self.record_path = str(path)
        self.record_edit.setText(str(path))
        row = rec.get("row") or {}
        sp = RU._num(row.get("stage_speed_mm_s"))
        if sp is not None and sp > 0 and self.speed.value() is None:
            self.speed.setValue(sp)
        ink = str(row.get("ink_id") or "").strip()
        if ink and not self.ink_combo.currentData():
            j = self.ink_combo.findData(ink)
            if j >= 0:
                self.ink_combo.setCurrentIndex(j)
        return rec

    def offer_record(self) -> None:
        """The Log tab's pending record (when one is loaded and none is linked here yet) is linked to the run."""
        if self.record_path is None:
            p = self._current_record()
            if p and Path(p).is_file():
                self.link_record(p)

    def _say_add(self, sev: str, text: str, tip: str = "") -> None:
        say(self.add_banner, sev, text, tip)

    def form(self) -> dict:
        return {"sheet": self.sheet_path, "date": self.date_edit.text().strip(),
                "ink": str(self.ink_combo.currentData() or ""), "speed": self.speed.value(),
                "file_label": (self.file_combo.currentData() if len(self.sheet_labels) > 1 else None),
                "record": self.record_path, "name": self.name_edit.text().strip(),
                "notes": self.notes_edit.text().strip()}

    def add_clicked(self) -> Optional[Path]:
        f = self.form()
        return self.add_run(f["sheet"], date=f["date"], ink=f["ink"], speed=f["speed"], notes=f["notes"],
                            file_label=f["file_label"], record=f["record"], name=f["name"])

    def add_run(self, sheet: Optional[str], *, date: str = "", ink: str = "", speed: Optional[float] = None,
                notes: str = "", file_label: Optional[str] = None, record: Optional[str] = None,
                name: str = "") -> Optional[Path]:
        """Store one run (`runs.make_run` → `runs.store`) in the runs folder; the path, or None with the reason said
        in the banner.  Nothing given is filled in; an existing run of that name is never replaced."""
        folder = self.folder()
        if folder is None:
            self._say_add("fail", "No runs folder: choose one, or set the registry folder in Settings › Records.")
            return None
        if not sheet:
            self._say_add("fail", "Choose the filled sheet of this print first.")
            return None
        try:
            known = [str(i) for i in (self._inks() or [])]
        except Exception:
            known = []
        try:
            run = RU.make_run(sheet, run_id=name, date=date, ink_id=ink, stage_speed_mm_s=speed, file_label=file_label,
                              print_record=record, notes=notes, known_inks=known or None)
            if RU.run_path(folder, run["run_id"]).exists():
                self._say_add("fail", "A run of that name is already in the folder: type another run name.",
                              str(RU.run_path(folder, run["run_id"])))
                return None
            p = RU.store(run, folder)
        except RU.RunError as e:
            self._say_add("fail", plain_error(str(e)))
            return None
        except OSError as e:
            self._say_add("fail", f"Not stored: {e.strerror or e}.")
            return None
        self.last_stored = p
        n_g = len(((run.get("fit") or {}).get("growth_um")) or {})
        self._say_add("ok", f"Run stored ({run['kind']}, {n_g} feature type(s) with a growth)"
                      + (" — synthetic values" if run.get("is_synthetic") else "") + ".", str(p))
        self._toast("ok", "Run stored in the runs folder (the print table is not written).")
        self.refresh(select=[run["run_id"]])
        return p

    # ------------------------------------------------------------------ the list
    def _build_list(self, lay) -> None:
        card = Card("Runs")
        f = QHBoxLayout()
        f.setSpacing(8)
        self.f_ink = QComboBox()
        self.f_ink.setToolTip("Show the runs of one ink")
        self.f_speed = QComboBox()
        self.f_speed.setToolTip("Show the runs at one stage speed")
        for w in (self.f_ink, self.f_speed):
            w.setMinimumWidth(170)
            w.currentIndexChanged.connect(lambda _i: self.apply_filter())
            f.addWidget(w)
        f.addStretch(1)
        self.count_lbl = label("", "caption")
        f.addWidget(self.count_lbl)
        self.b_refresh = Button("Refresh", "ghost", icon_name="refresh-cw", tooltip="Read the runs folder again")
        self.b_refresh.clicked.connect(lambda: self.refresh())
        f.addWidget(self.b_refresh)
        card.body.addLayout(f)
        tips = {"run_id": "The run's name (its file in the runs folder)",
                "pillar": "Growth per drop: typical (low–high)",
                "wall": "Growth per layer: typical (low–high)", "pad": "Growth per layer: typical (low–high)",
                "bead": "Bead width at its layer count", "kind": "Reference set or coupon; synthetic values are marked"}
        self.runs_model = RowsModel(self.RUN_COLUMNS, tooltips=tips)
        self.runs_table = DataTable(self.runs_model, sortable=True, stretch_col=len(self.RUN_COLUMNS) - 1)
        self.runs_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.runs_table.setMinimumHeight(170)
        self.runs_table.selectionModel().selectionChanged.connect(lambda *_a: self._sync_fit_button())
        card.body.addWidget(self.runs_table)
        lay.addWidget(card)

    def refresh(self, select: Optional[Sequence[str]] = None) -> list[dict]:
        """Read the runs folder again (its line and banner too: a first run makes the folder)."""
        self._say_folder()
        f = self.folder()
        self.all_runs = RU.list_runs(f) if f is not None else []
        for combo, values, every in ((self.f_ink, sorted({str(r.get("ink_id") or "") for r in self.all_runs}),
                                      "Every ink"),
                                     (self.f_speed, sorted({speed_text(r.get("stage_speed_mm_s")) for r in
                                                            self.all_runs}), "Every speed")):
            cur = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(every, None)
            for v in values:
                combo.addItem(v or "ink not recorded", v)
            j = combo.findData(cur) if cur is not None else 0
            combo.setCurrentIndex(max(0, j))
            combo.blockSignals(False)
        self.apply_filter()
        if select:
            self.select_runs(select)
        return self.all_runs

    def apply_filter(self) -> list[dict]:
        self.shown_runs = filter_runs(self.all_runs, ink=self.f_ink.currentData(), speed=self.f_speed.currentData())
        self.runs_model.set_rows([run_row(r) for r in self.shown_runs])
        self.count_lbl.setText(f"{len(self.shown_runs)} of {len(self.all_runs)} runs shown")
        self._sync_fit_button()
        return self.shown_runs

    def select_runs(self, ids: Sequence[str]) -> None:
        from PySide6.QtCore import QItemSelection, QItemSelectionModel
        sm = self.runs_table.selectionModel()
        proxy = self.runs_table._proxy                               # noqa: SLF001
        sel = QItemSelection()
        want = {str(i) for i in ids}
        for row in range(self.runs_model.rowCount()):
            if self.runs_model.row(row)["run_id"] in want:
                ix = proxy.mapFromSource(self.runs_model.index(row, 0))
                sel.select(ix, ix)
        sm.select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        self._sync_fit_button()

    def selected_runs(self) -> list[dict]:
        proxy = self.runs_table._proxy                               # noqa: SLF001
        ids = []
        for ix in self.runs_table.selectionModel().selectedRows():
            ids.append(self.runs_model.row(proxy.mapToSource(ix).row())["run_id"])
        by = {r["run_id"]: r for r in self.shown_runs}
        return [by[i] for i in sorted(set(ids)) if i in by]

    def runs_to_fit(self) -> list[dict]:
        """The selected runs, or every run shown when none is selected."""
        return self.selected_runs() or list(self.shown_runs)

    # ------------------------------------------------------------------ the fit
    def _build_fit(self, lay) -> None:
        card = Card("Fit preset")
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(label("Base preset", "label"))
        self.base_combo = QComboBox()
        self.base_combo.setToolTip("The preset the fitted one starts from: every value not fitted stays this preset's.")
        self.base_combo.setMinimumWidth(150)
        row.addWidget(self.base_combo)
        row.addWidget(label("Layer height from", "label"))
        self.layer_combo = QComboBox()
        for k, t in LAYER_FROM_ITEMS:
            self.layer_combo.addItem(t, k)
        self.layer_combo.setToolTip("Which feature type's growth per layer becomes the preset's layer height.")
        row.addWidget(self.layer_combo)
        row.addStretch(1)
        self.b_fit = Button("Fit preset", "primary", icon_name="sliders-horizontal",
                            tooltip="Fit one preset over the selected runs (none selected: every run shown)")
        self.b_fit.clicked.connect(lambda: self.fit_clicked())
        row.addWidget(self.b_fit)
        card.body.addLayout(row)
        self.fit_banner = Banner("info", "")
        self.b_pool = Button("Pool anyway", "secondary", tooltip="Fit these runs together all the same; the preset "
                                                                 "says which were pooled")
        self.b_pool.clicked.connect(self.pool_clicked)
        self.fit_banner.add_action(self.b_pool)
        self.fit_banner.finish_actions()
        self.fit_banner.hide()
        card.body.addWidget(self.fit_banner)
        self.fit_model = RowsModel(self.FIT_COLUMNS, decimals={"typical": 3, "low": 3, "high": 3})
        self.fit_table = DataTable(self.fit_model, sortable=False, stretch_col=len(self.FIT_COLUMNS) - 1)
        self.fit_table.setMinimumHeight(110)
        self.fit_table.hide()
        card.body.addWidget(self.fit_table)
        self.fit_text = QPlainTextEdit()
        self.fit_text.setProperty("role", "log")
        self.fit_text.setReadOnly(True)
        self.fit_text.setMaximumHeight(120)
        self.fit_text.hide()
        card.body.addWidget(self.fit_text)
        srow = QHBoxLayout()
        srow.setSpacing(8)
        srow.addWidget(label("Preset name", "label"))
        self.preset_name = QLineEdit()
        self.preset_name.setPlaceholderText("e.g. LFP-runs")
        self.preset_name.setToolTip("Saved as the next version of this name in your presets (earlier versions are "
                                    "kept); letters, digits, '-' and '_'.")
        self.preset_name.setMaximumWidth(260)
        self.preset_name.textChanged.connect(lambda _t: self._sync_save_button())
        srow.addWidget(self.preset_name)
        self.b_save = Button("Save preset", "secondary", icon_name="save",
                             tooltip="Save the fitted preset in your presets (pick it in the header afterwards)")
        self.b_save.clicked.connect(lambda: self.save_clicked())
        srow.addWidget(self.b_save)
        srow.addStretch(1)
        card.body.addLayout(srow)
        self.save_banner = Banner("ok", "")
        self.save_banner.hide()
        card.body.addWidget(self.save_banner)
        lay.addWidget(card)
        self.sync_presets()
        self._sync_save_button()

    def sync_presets(self) -> None:
        cur = self.base_combo.currentData()
        self.base_combo.blockSignals(True)
        self.base_combo.clear()
        try:
            opts = list(self._presets() or [])
        except Exception:
            opts = []
        for o in opts:
            self.base_combo.addItem(str(o), o)
        want = cur if cur is not None else self._current_preset()
        j = next((i for i in range(self.base_combo.count()) if str(self.base_combo.itemData(i)) == str(want)), 0)
        self.base_combo.setCurrentIndex(max(0, j))
        self.base_combo.blockSignals(False)

    def _sync_fit_button(self) -> None:
        n = len(self.runs_to_fit())
        self.b_fit.setEnabled(n >= 1 and not self._fit_busy)

    def _sync_save_button(self) -> None:
        self.b_save.setEnabled(self.fit is not None and bool(self.preset_name.text().strip()) and
                               self._save_fit is not None)

    def _say_fit(self, sev: str, text: str, tip: str = "", pool: bool = False) -> None:
        say(self.fit_banner, sev, text, tip)
        self.b_pool.setVisible(pool)

    def fit_clicked(self, *, pool_inks: bool = False, pool_speeds: bool = False, wait: bool = False) -> bool:
        """Fit a preset over the runs to fit.  Runs refused together are said, with Pool anyway, and not fitted.
        True when a fit was started (or, with `wait` or without a background pool, done)."""
        sel = self.runs_to_fit()
        self.fit, self.fit_error = None, None
        self.save_banner.hide()
        self._show_fit(None)
        if not sel:
            self._say_fit("info", "No run to fit: add runs, or clear the filters.")
            return False
        self.refusal = None if (pool_inks or pool_speeds) else pool_refusal(sel)
        if self.refusal is not None:
            self._say_fit("warn", self.refusal["text"], self.refusal["tip"], pool=True)
            self._sync_save_button()
            return False
        base = self.base_combo.currentData()
        if base is None:
            base = self._current_preset()
        layer_from = str(self.layer_combo.currentData() or "pillars")
        try:
            tp = self._fit_table_source()
        except Exception:
            tp = None
        self.fit_runs_used = sel
        self._fit_busy = True
        self._sync_fit_button()
        self._say_fit("info", f"Fitting a preset over {len(sel)} run(s)…")
        args = (sel, base)
        kw = dict(layer_from=layer_from, pool_inks=pool_inks, pool_speeds=pool_speeds,
                  table_path=str(tp) if tp else None)

        def done(res: dict) -> None:
            self._fit_ended(tp)
            self._fit_done(res)

        def failed(exc: BaseException) -> None:
            self._fit_ended(tp)
            self._fit_failed(exc)
        if self._bg is None or wait:
            try:
                res = fit_runs(*args, **kw)
            except Exception as exc:                              # said in the banner
                failed(exc)
                return True
            done(res)
            return True
        self._bg.submit("runs_fit", fit_runs, *args, on_done=done, on_error=failed, **kw)
        return True

    def pool_clicked(self) -> bool:
        r = self.refusal or {}
        return self.fit_clicked(pool_inks=bool(r.get("inks")), pool_speeds=bool(r.get("speeds")))

    def busy(self) -> bool:
        return self._fit_busy

    def _fit_ended(self, tp) -> None:
        self._fit_busy = False
        if tp:
            try:
                Path(tp).unlink(missing_ok=True)
            except OSError:
                pass
        self._sync_fit_button()

    def _fit_done(self, res: dict) -> None:
        self.fit = res
        n = len(res["ids"])
        types = ", ".join(r["type"].lower() for r in res["rows"])
        pooled = " — pooled" if res["notes"] else ""
        self._say_fit("ok", f"Fitted over {n} run(s): {types} (est.){pooled}.",
                      "\n".join(res["lines"]) + ("\n\nSynthetic runs in this fit: placeholder values, never for a "
                                                 "submission." if res["synthetic"] else ""))
        self._show_fit(res)
        self._sync_save_button()

    def _fit_failed(self, exc: BaseException) -> None:
        self.fit = None
        self.fit_error = plain_error(str(exc))
        if isinstance(exc, RU.PoolError):
            self.refusal = pool_refusal(self.fit_runs_used)
            if self.refusal is not None:
                self._say_fit("warn", self.refusal["text"], self.refusal["tip"], pool=True)
                return
        self._say_fit("fail", f"No preset fitted: {self.fit_error}")
        self._sync_save_button()

    def _show_fit(self, res: Optional[dict]) -> None:
        if res is None:
            self.fit_model.set_rows([])
            self.fit_table.hide()
            self.fit_text.setPlainText("")
            self.fit_text.hide()
            return
        rows = list(res["rows"])
        for b in res["bead"]:
            rows.append({"type": f"Bead width at {b['layers']} layers", "typical": b["mean"], "low": None,
                         "high": None, "per": "mean of the runs", "points": None, "runs": b["runs"]})
        self.fit_model.set_rows(rows)
        self.fit_table.show()
        self.fit_text.setPlainText("\n".join(res["lines"]) + (
            "\nSYNTHETIC runs in this fit: placeholder values, never for a submission." if res["synthetic"] else ""))
        self.fit_text.show()

    def save_clicked(self, name: Optional[str] = None) -> Any:
        """Save the fitted preset as the next version of the typed name (the preset library's own save)."""
        if self.fit is None:
            return None
        nm = (name if name is not None else self.preset_name.text()).strip()
        if name is not None:
            self.preset_name.setText(nm)
        from .presets_page import PresetError, check_id, family_of
        try:
            fam = family_of(nm)
            check_id(f"{fam}_v01")
        except PresetError as e:
            say(self.save_banner, "fail", plain_error(str(e)))
            return None
        if self._save_fit is None:
            return None
        info = self._save_fit(dict(self.fit["entry"]), self.fit["base"], family=fam,
                              source=runs_source(self.fit_runs_used))
        self.last_saved = info
        self.sync_presets()                              # the new preset is offered as a base from now on
        if info is None:
            say(self.save_banner, "fail", "Not saved as a preset: the reason is in the message shown.")
        else:
            say(self.save_banner, "ok", f"Saved in your presets as {info.id}.", str(getattr(info, "path", "") or ""))
        return info

    # ------------------------------------------------------------------ shown
    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self.sync_inks()
        self.sync_presets()
        self.offer_record()


__all__ = ["RunsTab", "runs_folder", "plain_error", "run_row", "filter_runs", "pool_refusal", "fit_runs",
           "runs_source", "K_RUNS", "RUNS_SUBFOLDER"]
