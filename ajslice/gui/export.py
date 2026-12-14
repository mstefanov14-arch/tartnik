"""
ajslice.gui.export — the Export sheet (Ctrl+E): every Streamlit download as a native save (v0.8).

Files: the whole-plan `.lsp` (primary), `summary.json`, `plan.json`, the `.dxf` archive — the bytes of
`H.build_exports(plan, summary)`; summary.json is the CLI's file for the same inputs, `H.cli_summary_json(...)` with
the band set chosen below (when valid) and the slice's estimate (v0.8 fix round); *Save all to folder…*.  Band files: count, per-band speeds and droplets, Z-raise,
per-band DXF → `H.build_bands(...)` → the zip, or its files into a folder, and the run sheet; the band checklist and
the new-drawing note (`H.band_checklist`, `H.new_drawing_note`).  Preview: the contact sheet
(`LayerSweep.contact_sheet(12)`) and the layer frames (`LayerSweep.save(folder, fmt, step)`).

Nothing is written except where the user chooses; heavy work runs in the window's `Background`.
"""
from __future__ import annotations

import io
import itertools
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QVBoxLayout,
                               QWidget)

from ..rules.constraints import validate_name
from ..services import helpers as H
from . import adapters as A
from . import tokens as T
from .sheets import Sheet
from .widgets import (Banner, Button, Card, CollapsibleSection, DataTable, NumberField, RowsModel, StatusLine, TagLabel,
                      WhyDropdown, clear_layout, label)

SP = T.SPACE
#: v1.4 (R20): plain column names ("layers k" → "Layers", "RAISE Z" → "Z raise")
BAND_COLUMNS = [("band", "Band", "int"), ("file", "File", "mono"), ("k", "Layers", "mono"),
                ("arc_diameter_um", "Droplet (µm)", "num"), ("speed_mm_s", "Speed (mm/s)", "num"),
                ("z_raise_um", "Z raise (µm)", "num"), ("predicted_features", "Features", "int")]


def fail_line(statuses) -> Optional[str]:
    """v1.4 (R07): the export sheet's first line when layers fail — "199 of 200 layers fail …", else None."""
    st = list(statuses or [])
    if not st:
        return None
    c = H.status_counts(st)
    n = int(c.get("fail", 0) or 0)
    if not n:
        return None
    return f"{n:,} of {len(st):,} layers fail — they print as they are."


def design_stl(cand) -> tuple:
    """(STL bytes, what it holds) of an optimized design (background).

    v1.1 fix round 2 (F3): the bytes are those of a mesh checked to reopen like the design (`design.design_mesh` →
    `optimize.stack.verified_mesh`, every mesh); when none does, (None, the plain reason) — no failing STL is written.
    The note counts the bodies by volume and containment (`design.bodies_text`: a void inside a body is part of it)."""
    from . import design as D
    from ..optimize.stack import ExportRefused
    try:
        mesh, how = D.design_mesh(cand)
    except ExportRefused as exc:
        return None, exc.reason
    if mesh is None or not len(getattr(mesh, "faces", ())):
        return None, "the design has no mesh"
    if how == "per_body":
        note = D.bodies_text(mesh, design_bodies(cand))
    else:
        n = D.n_shells(mesh)
        note = (f"{n} separate piece{'s' if n != 1 else ''}" + (" (one mesh: this build has no per-body export)"
                                                                if n > 1 else ""))
    return D.stl_bytes(mesh), note


def design_bodies(cand):
    """The design's own body count (its scores, `metrics.bodies`), None when it has none (v1.1 G: the Export note's
    count agrees with it)."""
    m = getattr(cand, "metrics", None)
    b = dict(getattr(m, "elements", None) or {}).get("bodies") if m is not None else None
    try:
        return int(b[1]) if isinstance(b, (tuple, list)) and len(b) == 2 else None
    except (TypeError, ValueError):
        return None


def with_optimized_record(data: bytes, cand, stl_note: str = "") -> bytes:
    """summary.json + the optimizer's record ("optimized": `candidates.candidate_record`, as `save_candidate`
    writes it) — what changed, the scores and the provenance travel with the export."""
    import json as _json
    try:
        doc = _json.loads(data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data)
    except Exception:
        return data
    try:
        from ..optimize.candidates import candidate_record
        rec = candidate_record(cand)
    except Exception:
        rec = {"name": getattr(cand, "name", ""), "intent": getattr(cand, "intent", "")}
    if stl_note:
        rec["stl"] = stl_note
    doc["optimized"] = rec
    out = _json.dumps(doc, indent=2, default=str, ensure_ascii=False)
    return out.encode("utf-8")


def _size(n: int) -> str:
    return f"{n / 1024:,.1f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:,.2f} MB"


def zip_members(data: bytes) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return [(n, zf.read(n)) for n in zf.namelist()]


def name_refusal(stem: str, n_bands: int = 0) -> Optional[tuple[str, str]]:
    """(why, the legal form) when `stem` cannot be the command of a .lsp (with `n_bands`: of its band files
    `<stem>_B<n>` too); None when it can."""
    from ..pipeline import safe_command_name
    names = [stem] + [f"{stem}_B{i}" for i in range(1, int(n_bands) + 1)]
    probs = [p for n in names for p in validate_name(n)]
    if not probs:
        return None
    legal = safe_command_name(stem)
    if n_bands:
        legal = legal[:48 - len(f"_B{int(n_bands)}")]
    return probs[0], legal


def plan_named(plan, stem: str):
    """The same plan under another name (nothing re-sliced; the geometry is shared): what a save under `stem` writes.
    A plan with the reference set gets it placed again under the new name (its sheet and file names are the stem's,
    as the command line writes them with that name)."""
    import copy
    p = copy.copy(plan)
    p.name = stem
    if getattr(plan, "reference_set", None) is not None and stem != plan.name:
        from ..refset import attach
        attach(p)
    return p


def reference_sheet(plan) -> tuple[str, Optional[bytes]]:
    """(`<name>_reference.csv`, its bytes) — the measurement sheet of the reference set the plan carries, as the
    command line writes it beside the export; ('', None) without one."""
    if getattr(plan, "reference_set", None) is None:
        return "", None
    from ..refset import sheet_csv, sheet_rows
    return f"{plan.name}_reference.csv", sheet_csv(sheet_rows(plan)).encode("utf-8")


def lsp_for_stem(plan, summary: dict, stem: str) -> bytes:
    """The .lsp written again for `stem`: command, header, part names, label and closing line are the stem's
    (`emit_lisp` of the plan under that name — never a search-and-replace in the written text)."""
    import tempfile
    from ..lisp.emit import emit_lisp
    with tempfile.TemporaryDirectory(prefix="ajslice_rename_") as td:
        return emit_lisp(plan_named(plan, stem), td, slice_report=summary or None).path.read_bytes()


def build_band_set(plan, summary: dict, n: int, speeds: str, drops: str, z_raise: bool, with_dxf: bool) -> tuple:
    """(H.build_bands(...), the band specs it used or None): the specs are what the CLI's summary.json lists
    (`lisp.bands.make_bands` with the same parsed inputs — deterministic)."""
    bb = H.build_bands(plan, summary, n, speeds, drops, z_raise, with_dxf=with_dxf)
    specs = None
    if bb.zip_bytes:
        from ..lisp.bands import make_bands
        sp = H.parse_float_list(speeds, n, plan.profile.scan_speed_mm_s, "speeds")
        dr = H.parse_float_list(drops, n, plan.profile.arc_diameter_um, "droplets")
        specs = make_bands(plan, n_bands=n, speeds=sp, droplets_um=dr, z_raise=z_raise)
    return bb, specs


# --------------------------------------------------------------------------- #
# v1.6: Check a .prg — the file VMTools wrote, against this design's predicted count (M7)
# --------------------------------------------------------------------------- #
_BAND_RE = re.compile(r"_B(\d+)(?![0-9A-Za-z])")


@dataclass
class PrgCheck:
    """What `check_prg` found: ``status`` "ok" | "warn" | "fail"; ``line`` the plain sentence; ``detail`` the rest (the
    file's own problems, how the band was told); the numbers (``band`` None = the whole design)."""
    status: str
    line: str
    detail: str
    n_features: int
    predicted: int
    expected: int
    band: Optional[int] = None
    path: str = ""


def prg_verdict(n_features: int, predicted: int, cal_box: bool) -> tuple[bool, str]:
    """(as predicted, the plain line) for a .prg of `n_features` against a design (or band) file predicting `predicted`
    features (geometry only) — M7: the calibration box prints, but the text does not, so a file
    with the box in it holds predicted + 1; text is never counted.  The OK / mismatch call is the CLI's own
    (`io.prg.compare_prediction`, `expected_features`) — one implementation; only the words are the app's."""
    from ..io.prg import PrgStats, compare_prediction, expected_features
    a, p = int(n_features), int(predicted)
    st = PrgStats(n_features=a)
    if compare_prediction(p, st, cal_box_kept=bool(cal_box)).startswith("OK"):
        if cal_box:                                  # v1.6.0 (UI review UI-05): the box's +1 is part of the prediction
            return True, f"{a:,} features, as predicted: {p:,} + 1 for the calibration box."
        return True, f"{a:,} features, as predicted."
    if cal_box and compare_prediction(p, st).startswith("OK"):
        # v1.6.0 (UI review UI-04, M7): the box prints — a file without it will not print it (`check_prg`: amber)
        return True, (f"{a:,} features — the calibration box is missing (expected {p + 1:,}), so it will not print. "
                      "To print it, run the .lsp again in a new, empty drawing and leave its layer on.")
    e = expected_features(p, bool(cal_box))
    diff = a - e
    line = (f"{a:,} features: {abs(diff):,} {'more' if diff > 0 else 'fewer'} than predicted ({p:,}"
            + (" + 1 for the calibration box" if cal_box else "") + ")")
    if e > 0 and a and a % e == 0:
        line += f" — exactly {a // e} × the prediction: the drawing may hold the design more than once."
    elif e > 0 and a and e % a == 0:
        line += f" — exactly 1/{e // a} of the prediction: copies or layers are missing from the drawing."
    else:
        line += " — run the .lsp again in a new, empty drawing, then VMTools."
    return False, line


def prg_band(path: str, header: Optional[dict], n_bands: int) -> Optional[int]:
    """The band a .prg is for, from its file name or the drawing VMTools names in it ("…_B2"); None when neither says
    or the number is not a band of this set."""
    for text in (Path(str(path)).stem, str((header or {}).get("Source File") or "")):
        m = _BAND_RE.findall(Path(text.replace("\\", "/")).stem if text else "")
        if m:
            b = int(m[-1])
            return b if 1 <= b <= int(n_bands) else None
    return None


def check_prg(path, predicted: int, cal_box: bool, bands: Optional[list] = None) -> PrgCheck:
    """Read the .prg at `path` (`io.prg.parse_prg`, the CLI's parser; nothing is written) and compare its features with
    the whole design's `predicted` count, or with one band's when the file is a band's (`bands`: the band table's rows,
    {"band", "predicted_features"}).  A file whose name does not say its band is compared with the whole design; when
    that misses and its count is exactly one band's, that band is named.

    Tartnik 1.7a (A10): the calibration square is drawn by the first file of a print only, so
    only band 1's .prg holds its count + 1; a later band's holds its count.  A row may say so itself (``cal_box``, as
    `ui._helpers.build_bands` writes it); otherwise band 1 draws it when the design has one."""
    from ..io.prg import expected_features, parse_prg
    st = parse_prg(path)
    rows = [r for r in (bands or []) if r.get("predicted_features") is not None]
    band = prg_band(str(path), st.header, len(rows)) if rows else None

    def row_box(r: dict) -> bool:
        return bool(r["cal_box"]) if r.get("cal_box") is not None else (bool(cal_box) and int(r["band"]) == 1)

    how = ""
    if band is not None:
        row = next(r for r in rows if int(r["band"]) == band)
        p, cal_box = int(row["predicted_features"]), row_box(row)
        how = f"Compared with band {band} (from the file's name)."
    else:
        p = int(predicted)
        ok, _ = prg_verdict(st.n_features, p, cal_box)
        if not ok and rows:
            hits = [r for r in rows if prg_verdict(st.n_features, int(r["predicted_features"]), row_box(r))[0]]
            if len(hits) == 1:
                band, p, cal_box = int(hits[0]["band"]), int(hits[0]["predicted_features"]), row_box(hits[0])
                how = f"The file's name does not say its band; its count is band {band}'s."
    ok, line = prg_verdict(st.n_features, p, cal_box)
    if band is not None:
        line = f"Band {band}: {line}"
    probs = [str(x).replace("!=", "≠") for x in st.problems]
    detail = " ".join(x for x in (how, ("Also in the file: " + "; ".join(probs) + ".") if probs else "") if x)
    box_missing = bool(cal_box) and int(st.n_features) == p      # v1.6.0 (UI-04): the design's count, no box
    return PrgCheck(status="ok" if ok and not probs and not box_missing else ("warn" if ok else "fail"), line=line,
                    detail=detail,
                    n_features=int(st.n_features), predicted=p, expected=expected_features(p, bool(cal_box)),
                    band=band, path=str(path))


class PrgDropCard(Card):
    """v1.6: the *Check a .prg* card — a .prg dropped on it, or chosen with its button, is read (never written)."""

    prgDropped = Signal(str)

    def __init__(self, title: str) -> None:
        super().__init__(title)
        self.setAcceptDrops(True)

    @staticmethod
    def _prg_url(ev) -> Optional[str]:
        md = ev.mimeData()
        for u in (md.urls() if md is not None and md.hasUrls() else []):
            p = u.toLocalFile()
            if p and p.lower().endswith(".prg"):
                return p
        return None

    def dragEnterEvent(self, ev) -> None:                       # noqa: N802 (Qt name)
        if self._prg_url(ev):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev) -> None:                            # noqa: N802 (Qt name)
        p = self._prg_url(ev)
        if p:
            ev.acceptProposedAction()
            self.prgDropped.emit(p)


_SHEET_IDS = itertools.count(1)


class FileRow(QWidget):
    """[title + what it is + file name · size] … [Save…]"""

    def __init__(self, title: str, what: str, *, primary: bool = False, tip: str = "",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(1)
        self.title = label(title, "title" if primary else "label")
        col.addWidget(self.title)
        self.what = label(what, "caption", wrap=True)
        self.what.setToolTip(tip)                       # v1.3: the longer story of a one-line caption
        self.what.setVisible(bool(what))                # v1.3 fix round (2026-11-07): none = the title's tooltip
        if not what and tip:
            self.title.setToolTip(tip)
        col.addWidget(self.what)
        self.file = label("", "code")
        col.addWidget(self.file)
        lay.addLayout(col, 1)
        self.btn = Button("Save…", "primary" if primary else "secondary", icon_name="download")
        lay.addWidget(self.btn, 0, Qt.AlignmentFlag.AlignVCenter)

    def set_file(self, name: str, data: Optional[bytes], reason: str = "") -> None:
        self.file.setText(f"{name}  ·  {_size(len(data))}" if data else (name or "—"))
        self.btn.setEnabled(bool(data))
        self.btn.setToolTip(f"Save {name}" if data else (reason or "not available"))


class ExportSheet(Sheet):
    """The export sheet for one plan (the window makes one per plan and reuses it).

    v1.1 A1: with `design` (an optimizer `Candidate` held in memory) the sheet also writes the design's STL — each
    body its own shell when `stack_to_mesh(per_body=True)` is in this build — and summary.json carries the
    optimizer's record (`candidates.candidate_record`); `designSaved(path)` fires once the STL is written."""

    designSaved = Signal(str)
    optimizeRequested = Signal()                # v1.4 (R07): the FAIL line's *Optimize for AJ…*
    multiRequested = Signal()
    # v1.1 G4: the pending print record next to the .lsp (`cli.write_pending_record`, the CLI's own function) and the
    # optional print report — `exported(lsp, files)` once a .lsp is written, `logRequested(record)` from the banner
    exported = Signal(str, list)
    logRequested = Signal(str)
    reportRequested = Signal(str, list)

    def __init__(self, host: QWidget, *, plan, summary: dict, statuses, key, bg, save_bytes: Callable,
                 save_folder: Callable, pick_folder: Callable, toast: Callable, last_frames_dir: str,
                 estimate: Optional[dict] = None, design=None) -> None:
        super().__init__(host, "Export", width=820, tall=True,
                         subtitle="Lab route: .lsp → AutoCAD → APPLOAD → command → VMTools → .prg")
        self.subtitle.setToolTip("Lab route: .lsp → AutoCAD → APPLOAD → type the command → VMTools extension → .prg "
                                 "(the DXF is an archive copy only).")
        self.plan, self.summary, self.statuses, self.key = plan, summary, list(statuses or []), key
        self._bg, self._save, self._save_folder, self._pick_folder, self._toast = (bg, save_bytes, save_folder,
                                                                                    pick_folder, toast)
        self.estimate = estimate
        self.design = design
        self.stl: Optional[bytes] = None
        self.stl_note = ""
        self.stl_done = False                   # v1.1 fix round 2 (F3): the STL was built or refused
        self._sid = next(_SHEET_IDS)            # background slots of THIS sheet (two sheets may coexist)
        self.bundle: Optional[H.ExportBundle] = None
        self.bands: Optional[H.BandBundle] = None
        self.band_specs = None
        self._band_args: Optional[tuple] = None
        self.sheet_png: Optional[bytes] = None
        self._sweep = None
        emit_ok = bool(plan.columns or plan.paths)
        self.name_probs = validate_name(plan.name)

        self.head_banner = Banner("fail", "")
        self.head_banner.setVisible(bool(self.name_probs) or not emit_ok)
        if self.name_probs:
            self.head_banner.set("fail", A.esc("; ".join(self.name_probs)))
        elif not emit_ok:
            self.head_banner.set("warn", "Nothing to emit: the plan has no columns or paths (everything was sub-trace or "
                                         "empty).")
        self.body.addWidget(self.head_banner)
        # v1.4 (R07): a design with FAIL layers says so first, with the way to fix it; *Save…* is secondary then
        self.fail_text = fail_line(self.statuses)
        self.fail_banner = Banner("fail", A.esc(self.fail_text or ""))
        self.fail_banner.setToolTip("The export writes the design as sliced, failing layers included. Optimize for AJ "
                                    "redesigns it so every layer prints; the original stays as it is.")
        self.b_optimize = Button("Optimize for AJ…", "primary", icon_name="scaling",
                                 tooltip="Close Export and redesign the shape so every layer prints.")
        self.b_optimize.clicked.connect(self.optimizeRequested)
        self.fail_banner.add_action(self.b_optimize)
        self.fail_banner.finish_actions()
        self.fail_banner.setVisible(bool(self.fail_text))
        self.body.addWidget(self.fail_banner)
        failing = bool(self.fail_text)

        # ---------------- files
        files = Card("Files")
        # v1.3 fix round (2026-11-07): the .lsp's route is the sheet's subtitle (the lab route) — said once; the
        # titles say the kind of file, the file's own name is the line under it
        self.r_lsp = FileRow("AutoLISP .lsp", "", primary=not failing,
                             tip="The whole plan for AutoCAD: APPLOAD, type the command, then the VMTools extension "
                                 "writes the .prg.")
        self.r_sum = FileRow("Summary .json", "The slice's summary, the same file the command line writes.",
                             tip="The slice's summary for the same inputs, the same file the command line writes: the "
                                 "summary, the files, the lab route, the band set chosen below and the slice's "
                                 "estimate.")
        self.r_plan = FileRow("Plan .json", "The whole plan with its geometry, as the library stores it.",
                              tip="The whole plan with its geometry, as the library stores it — not the shorter plan "
                                  "summary without geometry.")
        self.r_dxf = FileRow("DXF archive", "An archive copy only — never part of the lab route.")
        for r in (self.r_lsp, self.r_sum, self.r_plan, self.r_dxf):
            files.body.addWidget(r)
        # the reference pillar and wall (Settings › Rules): their measurement sheet beside the export
        self.ref_name, self.ref_csv = reference_sheet(plan)
        self.r_ref = None
        if self.ref_csv is not None:
            self.r_ref = FileRow("Reference measurement sheet", "Height and width of the reference pillar and wall, "
                                 "to fill in after the print.",
                                 tip="One row per measurement of the reference pillar and wall printed beside the "
                                     "part. Fill it in after the print, then add it as a run in Print records › Runs.")
            files.body.addWidget(self.r_ref)
            self.r_ref.set_file(self.ref_name, self.ref_csv)
            self.r_ref.btn.clicked.connect(lambda: self._save(self.ref_csv, self.ref_name, "CSV (*.csv)", "export"))
        self.r_stl = None
        if design is not None:                  # v1.1 A1: the optimized design's own shape
            self.r_stl = FileRow("Design STL", "The optimized shape — each body its own shell, so the joints stay open.",
                                 tip="The optimized shape (in memory until now) — each body its own shell, so the "
                                     "joints stay open in AutoCAD and in a re-slice.")
            files.body.addWidget(self.r_stl)
            self.r_stl.btn.clicked.connect(self._save_stl)
        self.r_lsp.btn.clicked.connect(lambda: self._save_one("lsp"))
        self.r_sum.btn.clicked.connect(lambda: self._save_one("summary"))
        self.r_plan.btn.clicked.connect(lambda: self._save_one("plan"))
        self.r_dxf.btn.clicked.connect(lambda: self._save_one("dxf"))
        # ---- v1.1 G4: the print record + the report (the window sets record_info → (sets, note))
        self.record_sets: dict = {}
        self.record_note = ""
        self.record_info = None
        self.pending_path: Optional[Path] = None
        self.report_box = QCheckBox("Also write a print report (PDF)")
        self.report_box.setToolTip("<name>_report.pdf next to the .lsp: views, the profile with its provenance, the "
                                   "flags in plain words, the run sheet, the file hashes (Qt's PDF writer)")
        self.report_box.toggled.connect(self._report_toggled)
        files.body.addWidget(self.report_box)
        self.record_banner = Banner("ok", "")
        self.b_log = Button("Log this print…", "secondary", icon_name="file-text",
                            tooltip="After printing: the form for registry/prints.csv (one row, after you confirm)")
        self.b_log.clicked.connect(lambda: self.logRequested.emit(str(self.pending_path or "")))
        self.record_banner.add_action(self.b_log)
        self.record_banner.finish_actions()
        self.record_banner.hide()
        files.body.addWidget(self.record_banner)
        arow = QHBoxLayout()
        self.b_all = Button("Save to folder…", "primary" if design is not None else "secondary",
                            icon_name="folder-open",
                            tooltip="The files above into one folder you choose."
                            if design is not None or self.r_ref is not None else
                            "The four files above into one folder you choose.")
        self.b_all.clicked.connect(self._save_all)
        arow.addWidget(self.b_all)
        arow.addStretch(1)
        files.body.addLayout(arow)
        self.files_notes = QVBoxLayout()
        files.body.addLayout(self.files_notes)
        self.body.addWidget(files)

        # ---------------- bands
        bands = Card("Band files")
        # v1.3 fix round (2026-11-07): in words; the file names are the tooltip
        bcap = label("One .lsp per band (nozzle cleaning between bands), the run sheet and the summary.", "caption",
                     wrap=True)
        bcap.setToolTip("Multi-file print: <name>_B1..Bn.lsp + the run sheet + <name>_summary.json.")
        bands.body.addWidget(bcap)
        self.bands_card = bands
        n = max(1, int(plan.n_layers))
        self.bands_ok = plan.n_layers >= 2 and emit_ok
        if not self.bands_ok:
            bands.body.addWidget(label("single-layer or empty plan — bands not applicable", "muted"))
        else:
            # v1.4 (R20): the three fields on one row (each label above its own field, with room), the options on
            # the next row; "comma list" said by the placeholder and the tooltip
            g = QHBoxLayout()
            g.setSpacing(18)
            self.n_bands = NumberField(minimum=1, maximum=n, step=1, integer=True, value=min(4, n))
            self.speeds = QLineEdit()
            self.speeds.setPlaceholderText("blank = profile")
            self.speeds.setToolTip("One speed per band, comma separated (e.g. 0.25, 0.3, 0.35); blank = the profile's.")
            self.drops = QLineEdit()
            self.drops.setPlaceholderText("blank = profile")
            self.drops.setToolTip("One arc diameter per band, comma separated (e.g. 30, 30, 28): the Arc radius "
                                  "scales with it; blank = the profile's.")
            for w, t, wd in ((self.n_bands, "Bands", 80), (self.speeds, "Speeds (mm/s)", 190),
                             (self.drops, "Arc diameters (µm)", 190)):
                c = QVBoxLayout()
                c.setSpacing(3)
                c.addWidget(label(t, "label"))
                w.setFixedWidth(wd)
                c.addWidget(w)
                g.addLayout(c)
            g.addStretch(1)
            bands.body.addLayout(g)
            c = QHBoxLayout()
            c.setSpacing(18)
            self.zr = QCheckBox("Z raise")
            self.zr.setChecked(True)
            self.zr.setToolTip("Raises each band by its first layer × the layer height, from the band-1 datum "
                               "[VERIFY].")
            self.bdxf = QCheckBox("Per-band DXF archive copies")
            c.addWidget(self.zr)
            c.addWidget(self.bdxf)
            c.addStretch(1)
            bands.body.addLayout(c)
            self.bands_notes = QVBoxLayout()
            bands.body.addLayout(self.bands_notes)
            self.bands_model = RowsModel(BAND_COLUMNS, decimals={"arc_diameter_um": 1, "speed_mm_s": 3, "z_raise_um": 1})
            self.bands_table = DataTable(self.bands_model, sortable=False, stretch_col=1)
            self.bands_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)   # v1.4 (R19): "…_B1.lsp" stays legible
            bands.body.addWidget(self.bands_table)
            brow = QHBoxLayout()
            self.b_zip = Button("Save .zip…", "secondary", icon_name="archive")
            self.b_zip.clicked.connect(self._save_zip)
            self.b_bfolder = Button("Save to folder…", "secondary", icon_name="folder-open")
            self.b_bfolder.clicked.connect(self._save_bands_folder)
            self.b_rs = Button("Save run sheet…", "secondary", icon_name="file-text")
            self.b_rs.clicked.connect(self._save_runsheet)
            for b in (self.b_zip, self.b_bfolder, self.b_rs):
                brow.addWidget(b)
            brow.addStretch(1)
            bands.body.addLayout(brow)
            self.bands_state = label("", "caption", wrap=True)
            bands.body.addWidget(self.bands_state)
            text, src = H.band_checklist(plan.name, None)
            # v1.3: the checklist's first sentence on the banner; the steps for each band behind a
            # collapsed dropdown (and the whole text in the tooltip); where the wording comes from in its Basis
            self.checklist = Banner("info", "")
            self.checklist.hide()               # v1.3 fix round (2026-11-07): its line is inside Steps for each band
            bands.body.addWidget(self.checklist)
            self.checklist_steps = WhyDropdown("Steps for each band", rich_title=False)
            bands.body.addWidget(self.checklist_steps)
            nd, nd_src = H.new_drawing_note()
            full_nd = ("One drawing per band file — " + nd.rstrip(". ")
                       + (" (passes = 1: no copy pass in these files)." if plan.passes <= 1 else "."))
            # v1.4 (R20): an instruction, not a warning — the info edge
            self.newdrawing = Banner("info", "<b>One drawing per band file</b> — load each into a new, empty "
                                             "drawing.")
            self.newdrawing.setToolTip(full_nd)
            if "[VERIFY" in nd:
                self.newdrawing.add_action(TagLabel("VERIFY", "verify", "Copy passes select by layer across the "
                                                                        "whole drawing — check it in AutoCAD."))
                self.newdrawing.finish_actions()
            bands.body.addWidget(self.newdrawing)
            self.wording = label(f"wording from {src}; new-drawing note from {nd_src}", "caption", wrap=True)
            self.checklist_steps.add_basis(self.wording)
            self.checklist_steps._update_basis()
            self.rs_sec = CollapsibleSection("Run sheet", expanded=False)
            self.rs_text = QPlainTextEdit()
            self.rs_text.setProperty("role", "log")
            self.rs_text.setReadOnly(True)
            self.rs_text.setMinimumHeight(220)
            self.rs_sec.body.addWidget(self.rs_text)
            bands.body.addWidget(self.rs_sec)
            self._btimer = QTimer(self)
            self._btimer.setSingleShot(True)
            self._btimer.setInterval(300)
            self._btimer.timeout.connect(self._build_bands)
            self.n_bands.textEdited.connect(lambda _t: self._band_edited())
            self.n_bands.valueEdited.connect(lambda _v: self._band_edited())      # ↑ / ↓ / wheel steps
            self.speeds.textEdited.connect(lambda _t: self._band_edited())
            self.drops.textEdited.connect(lambda _t: self._band_edited())
            self.zr.toggled.connect(lambda _on: self._band_edited())
            self.bdxf.toggled.connect(lambda _on: self._band_edited())
        self.body.addWidget(bands)

        # ---------------- v1.6: the .prg VMTools wrote, against this design's count (read only)
        self.prg_card = PrgDropCard("Check a .prg")
        cap_ = label("Drop the .prg VMTools wrote here, or choose it, to count its features. It is only read.",
                     "caption", wrap=True)
        cap_.setToolTip("After VMTools: the .prg it wrote, dropped here or chosen, is read and its features compared "
                        "with this design's count (the calibration box prints as one more; its text never does). "
                        "Nothing is written.")
        self.prg_card.body.addWidget(cap_)
        prow_ = QHBoxLayout()
        self.b_prg = Button("Choose .prg…", "secondary", icon_name="search",
                            tooltip="Read a .prg and count its features (nothing is written). A band's file, named "
                                    "…_B2, is compared with band 2.")
        self.b_prg.clicked.connect(self._choose_prg)
        prow_.addWidget(self.b_prg)
        prow_.addStretch(1)
        self.prg_card.body.addLayout(prow_)
        self.prg_line = StatusLine("info", "")
        self.prg_line.hide()
        self.prg_card.body.addWidget(self.prg_line)
        self.prg_detail = label("", "caption", wrap=True)
        self.prg_detail.hide()
        self.prg_card.body.addWidget(self.prg_detail)
        self.prg_result: Optional[PrgCheck] = None
        self.prg_card.prgDropped.connect(self.check_prg_file)
        self.prg_card.setEnabled(emit_ok)
        self.body.addWidget(self.prg_card)

        # ---------------- preview + frames
        prev = Card("Preview and layer frames")
        prow = QHBoxLayout()
        prow.setSpacing(16)
        self.sheet_view = QLabel()
        self.sheet_view.setProperty("role", "thumb")
        self.sheet_view.setFixedSize(300, 220)
        self.sheet_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sheet_view.setText("rendering the contact sheet…")
        prow.addWidget(self.sheet_view, 0, Qt.AlignmentFlag.AlignTop)
        pc = QVBoxLayout()
        pc.setSpacing(8)
        pc.addWidget(label("Contact sheet", "label"))
        pc.addWidget(label("12 evenly spaced layers with a one-line header (the library keeps one per version).",
                           "caption", wrap=True))
        self.b_sheet = Button("Save PNG…", "secondary", icon_name="image")
        self.b_sheet.setEnabled(False)
        self.b_sheet.clicked.connect(self._save_sheet)
        pc.addWidget(self.b_sheet, 0, Qt.AlignmentFlag.AlignLeft)
        pc.addSpacing(8)
        pc.addWidget(label("Layer frames", "label"))
        frames_cap = label("One picture per layer (PNG) or one movie (MP4, else a GIF).", "caption", wrap=True)
        frames_cap.setToolTip("One picture per layer (PNG) or one movie (MP4; an animated GIF when ffmpeg is "
                              "missing) — the only thing that writes frames.")
        pc.addWidget(frames_cap)
        fr = QHBoxLayout()
        fr.setSpacing(6)
        self.frames_dir = QLineEdit(str(Path(last_frames_dir) / plan.name))
        self.frames_dir.setToolTip("Folder for the frames (created when needed)")
        fr.addWidget(self.frames_dir, 1)
        b_browse = Button("Browse…", "secondary")
        b_browse.clicked.connect(self._browse_frames)
        fr.addWidget(b_browse)
        pc.addLayout(fr)
        fr2 = QHBoxLayout()
        fr2.setSpacing(8)
        self.fmt = QComboBox()
        self.fmt.addItems(["png", "mp4"])
        self.fmt.setFixedWidth(80)
        self.fmt.currentTextChanged.connect(lambda _t: self._frames_label())
        self.step = NumberField(minimum=1, maximum=n, step=1, integer=True, value=1, unit="")
        self.step.setFixedWidth(80)
        self.step.valueEdited.connect(lambda _v: self._frames_label())
        fr2.addWidget(label("Format", "muted"))
        fr2.addWidget(self.fmt)
        fr2.addWidget(label("Every n-th layer", "muted"))
        fr2.addWidget(self.step)
        fr2.addStretch(1)
        pc.addLayout(fr2)
        self.b_frames = Button("Save frames", "secondary", icon_name="save")
        self.b_frames.clicked.connect(self._save_frames)
        pc.addWidget(self.b_frames, 0, Qt.AlignmentFlag.AlignLeft)
        pc.addStretch(1)
        prow.addLayout(pc, 1)
        prev.body.addLayout(prow)
        self.body.addWidget(prev)
        self.multi_sec = CollapsibleSection("Multi-material", expanded=False)
        self.multi_sec.content.setProperty("uiText", "detail")
        self.multi_note = label(
            "Several inks, by height or by body, in the Multi-material sheet; it reads the optimized design.",
            "caption", wrap=True)
        self.multi_note.setToolTip(
            "Open Multi-material… (Ctrl+Shift+M). The same job as a command line is behind its Copy CLI button.")
        self.multi_sec.body.addWidget(self.multi_note)
        self.b_open_multi = Button("Open Multi-material…", "secondary", icon_name="layers-2",
                                   tooltip="Close Export and open the interactive Multi-material sheet (Ctrl+Shift+M).")
        self.b_open_multi.clicked.connect(lambda: (self.close_sheet(), self.multiRequested.emit()))
        self.multi_sec.body.addWidget(self.b_open_multi, 0, Qt.AlignmentFlag.AlignLeft)
        self.body.addWidget(self.multi_sec)
        self.body.addStretch(1)
        self._frames_label()
        if not plan.n_layers:
            self.b_frames.setEnabled(False)
            self.b_frames.setToolTip("plan has nothing to draw")

        for r in (self.r_lsp, self.r_sum, self.r_plan, self.r_dxf):
            r.set_file("preparing…", None, "preparing the files…")
        self.b_all.setEnabled(False)
        self._start()

    # ------------------------------------------------------------------ build (background)
    def slot(self, name: str) -> str:
        return f"{name}#{self._sid}"

    def dispose(self) -> None:
        """The plan was replaced: drop this sheet's pending work and free it (bundle, bands, sweep)."""
        for n in ("exports", "bands", "contact_sheet", "frames", "stl", "prg"):
            if self._bg.busy(self.slot(n)):
                self._bg.supersede(self.slot(n))
        self.close_sheet()
        self.bundle = self.bands = self.band_specs = self.sheet_png = self._sweep = None
        self.design = self.stl = None
        self.hide()
        self.deleteLater()

    def _start(self) -> None:
        self._bg.submit(self.slot("exports"), H.build_exports, self.plan, self.summary, on_done=self._got_bundle,
                        on_error=lambda e: self._files_note(f"export failed: {e.__class__.__name__}: {e}"))
        if self.r_stl is not None:
            self.r_stl.set_file("preparing…", None, "preparing the design's STL…")
            self._bg.submit(self.slot("stl"), design_stl, self.design, on_done=self._got_stl,
                            on_error=lambda e: self.r_stl.set_file(f"{self.plan.name}.stl", None,
                                                                   f"STL failed: {e.__class__.__name__}: {e}"))
        if self.bands_ok:
            self._build_bands()
        if self.plan.n_layers:
            self._bg.submit(self.slot("contact_sheet"), self._contact_sheet, on_done=self._got_sheet,
                            on_error=lambda e: self.sheet_view.setText(f"contact sheet unavailable: {e}"))

    def sweep(self):
        if self._sweep is None:
            from ..preview.frames import LayerSweep
            self._sweep = LayerSweep(self.plan, layer_status=self.statuses or None)
        return self._sweep

    def _contact_sheet(self) -> bytes:
        return self.sweep().contact_sheet(12)

    def _got_sheet(self, png: bytes) -> None:
        self.sheet_png = png
        pm = QPixmap()
        pm.loadFromData(png)
        self.sheet_view.setPixmap(pm.scaled(self.sheet_view.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
        self.b_sheet.setEnabled(True)

    def _got_bundle(self, b: H.ExportBundle) -> None:
        self.bundle = b
        emit_ok = bool(self.plan.columns or self.plan.paths)
        why = "; ".join(self.name_probs) if self.name_probs else ("" if emit_ok else "nothing to emit")
        ok = not self.name_probs
        n = b.predicted_features if b.predicted_features is not None else self.plan.predicted_features()
        self.r_lsp.set_file(b.lsp_name or f"{self.plan.name}.lsp", b.lsp if (ok and emit_ok) else None,
                            why or "emit_lisp failed (see the notes)")
        if b.lsp and ok and emit_ok:
            self.r_lsp.title.setText(f"AutoLISP .lsp · {int(n):,} features"     # v1.6.0 (UI-05): M7's +1
                                     + (" + 1 calibration box" if getattr(self.plan, "cal_box_mm", None) else ""))
            if self.r_ref is not None:              # the count includes the reference set: said where it is shown
                self.r_lsp.title.setToolTip(A.reference_count_note(self.plan).strip())
        self.r_sum.set_file(b.summary_json_name, self.summary_json() if ok else None, why)
        self.r_plan.set_file(b.plan_json_name, b.plan_json if ok else None, why)
        self.r_dxf.set_file(b.dxf_name or f"{self.plan.name}.dxf", b.dxf if (ok and emit_ok) else None,
                            why or "DXF archive export unavailable")
        self.b_all.setEnabled(ok)
        self.b_all.setToolTip("" if ok else why)
        for e in b.errors:
            self._files_note(f"note: {e}")

    def _got_stl(self, res: tuple) -> None:
        data, note = res
        self.stl, self.stl_note = data, note
        self.stl_done = True                    # v1.1 fix round 2 (F3): built, or refused — never rebuilt per save
        self.r_stl.set_file(f"{self.plan.name}.stl", data, note or "no mesh")
        if data:
            self.r_stl.what.setText(f"The optimized shape (in memory until now) — {note}.")
        else:                                   # the plain reason, on the row and once under the files
            why = (note[:1].upper() + note[1:]) if note else "No design STL"
            why += "" if why.endswith(".") else "."
            self.r_stl.what.setText(why)
            self._files_note(why)

    def stl_now(self) -> Optional[bytes]:
        """The STL, built here when the background build has not finished (a save never waits silently); a refused
        one (`design_stl` → None) is not built again."""
        if self.stl is None and self.design is not None and not getattr(self, "stl_done", False):
            if self._bg.busy(self.slot("stl")):
                self._bg.supersede(self.slot("stl"))
            self._got_stl(design_stl(self.design))
        return self.stl

    def _save_stl(self) -> None:
        data = self.stl_now()
        if data:
            p = self._save(data, f"{self.plan.name}.stl", "STL (*.stl)", "export")
            if p:
                self.designSaved.emit(str(p))

    def _files_note(self, text: str) -> None:
        self.files_notes.addWidget(label(text, "caption", wrap=True))

    def band_inputs(self) -> tuple:
        return (int(self.n_bands.value() or 1), self.speeds.text(), self.drops.text(), self.zr.isChecked(),
                self.bdxf.isChecked())

    def bands_current(self) -> bool:
        """The band files on hand were built from the inputs on screen (and those inputs are valid)."""
        return (self.bands_ok and self.bands is not None and self.n_bands.isValid() and not self._btimer.isActive()
                and self._band_args == self.band_inputs() and not self._bg.busy(self.slot("bands")))

    def _band_saves(self, enabled: bool, why: str = "") -> None:
        for b in (self.b_zip, self.b_bfolder, self.b_rs):
            b.setEnabled(enabled)
            if not enabled:
                b.setToolTip(why)

    def _band_edited(self) -> None:
        """An edit invalidates the band files on hand at once: the saves wait for the rebuild."""
        if not self.n_bands.isValid():
            self._btimer.stop()
            self._band_saves(False, f"Bands: {self.n_bands.message()}")
            self.bands_state.setText(f"Fix the band count ({self.n_bands.message().lower()}) — nothing to save yet.")
            self._refresh_summary()
            return
        self._band_saves(False, "Preparing the band files for the inputs above…")
        self.bands_state.setText("preparing the band files…")
        self._btimer.start()

    def _build_bands(self) -> None:
        self._btimer.stop()
        if not self.n_bands.isValid():
            self._band_edited()
            return
        n, sp, dr, zr, dxf = self.band_inputs()
        self.bands_state.setText("preparing the band files…")
        self._band_saves(False, "Preparing the band files for the inputs above…")
        self._band_args = (n, sp, dr, zr, dxf)
        self._bg.submit(self.slot("bands"), build_band_set, self.plan, self.summary, n, sp, dr, zr, dxf,
                        on_done=self._got_bands,
                        on_error=lambda e: self.bands_state.setText(f"band files failed: {e}"))

    def _ensure_bands(self) -> bool:
        """A save during the debounce builds from the CURRENT inputs first (synchronously; never the previous set)."""
        if self.bands_current():
            return True
        if not self.n_bands.isValid():
            return False
        self._btimer.stop()
        n, sp, dr, zr, dxf = self.band_inputs()
        self._band_args = (n, sp, dr, zr, dxf)
        if self._bg.busy(self.slot("bands")):
            self._bg.supersede(self.slot("bands"))
        self._got_bands(build_band_set(self.plan, self.summary, n, sp, dr, zr, dxf))
        return self.bands is not None and bool(self.bands.zip_bytes)

    def _got_bands(self, res) -> None:
        bb, specs = res
        self.bands, self.band_specs = bb, specs
        clear_layout(self.bands_notes)
        for e in bb.errors:
            self.bands_notes.addWidget(label(f"note: {e}", "caption", wrap=True))
        self.bands_model.set_rows(bb.rows)
        self.bands_table.fit_height(8)
        self.bands_table.setVisible(bool(bb.rows))
        ok = bool(bb.zip_bytes) and not self.name_probs
        n = self._band_args[0]
        why = ("; ".join(self.name_probs) if self.name_probs else
               ("; ".join(bb.errors) or "the band files could not be built"))
        self.b_zip.setEnabled(ok)
        self.b_zip.setText("Save .zip…")
        self.b_zip.setToolTip(f"B1..B{n} + run sheet + summary.json in one zip" if ok else why)
        self.b_bfolder.setEnabled(ok)
        self.b_bfolder.setToolTip(f"B1..B{n}, the run sheet and summary.json into a folder" if ok else why)
        self.b_rs.setEnabled(bool(bb.runsheet) and not self.name_probs)
        self.b_rs.setToolTip(f"{self.plan.name}_runsheet.md" if self.b_rs.isEnabled() else why)
        self.bands_state.setText(f"{bb.zip_name} · {_size(len(bb.zip_bytes))}" if bb.zip_bytes else
                                 "No band files for these inputs — see the note above.")
        text, _src = H.band_checklist(self.plan.name, n)
        self._set_checklist(text)
        self.rs_text.setPlainText(bb.runsheet or "")
        self._refresh_summary()

    def _set_checklist(self, text: str) -> None:
        """v1.3: "Band checklist — B1 → B4 in order; …" (its first sentence) on the banner, each band's
        steps as bullets in the collapsed dropdown, the whole checklist in the banner's tooltip."""
        from ..services import plain as P
        head, sep, steps = str(text).partition(" For each band: ")
        self.checklist.set("info", "<b>Band checklist</b> — " + A.esc(head.strip()))
        self.checklist.setToolTip("Band checklist — " + str(text))
        bullets: list = []
        for x in (steps.rstrip(". ").split(" → ") if sep else [str(text)]):
            x = x.strip()
            if bullets and x.startswith("."):            # "VMTools extension → .prg" is one step
                bullets[-1] += " → " + x
            elif x:
                bullets.append(x)
        # v1.3 fix round (2026-11-07): the checklist's line heads the dropdown (no banner of its own)
        self.checklist_steps.set_rationale(P.Rationale(heading=f"Band checklist — {head.strip()}"
                                                               + (" For each band, in order:" if sep else ""),
                                                       bullets=bullets))
        self.checklist_steps.title.setToolTip("Band checklist — " + str(text))
        self.checklist_steps._update_basis()

    # ------------------------------------------------------------------ summary.json (the CLI's)
    def summary_json(self) -> Optional[bytes]:
        """`H.cli_summary_json(plan, summary, files, bands, band_results, estimate)`: the files this sheet writes, the
        band set on screen when it is current and valid, the slice's estimate."""
        b = self.bundle
        if b is None:
            return None
        files = [n for n in (b.lsp_name, b.dxf_name) if n]
        bands = results = None
        bb = self.bands
        if bb is not None and bb.zip_bytes and self.band_specs and self.bands_current():
            bands = self.band_specs
            results = [SimpleNamespace(path=Path(r["file"]), predicted_features=r.get("predicted_features"))
                       for r in bb.rows]
            files += [n for n, _ in zip_members(bb.zip_bytes) if not n.endswith(("_plan.json", "_summary.json"))
                      and n != self.ref_name]
        files += [n for n in (b.plan_json_name, self.ref_name, b.summary_json_name) if n]
        if self.design is not None:
            files.append(f"{self.plan.name}.stl")
        plan = self.plan
        if bands is not None and getattr(plan, "reference_set", None) is not None:
            import copy                             # with bands: a slot per band file, as the band files have it
            from ..refset import attach
            plan = copy.copy(plan)
            attach(plan, bands=bands)
        data = H.cli_summary_json(plan, self.summary, files, bands, results, self.estimate)
        if self.design is not None and data:
            data = with_optimized_record(data, self.design, self.stl_note)
        return data

    def _refresh_summary(self) -> None:
        b = self.bundle
        if b is not None and not self.name_probs:
            self.r_sum.set_file(b.summary_json_name, self.summary_json())

    # ------------------------------------------------------------------ saves
    def _save_one(self, what: str) -> None:
        b = self.bundle
        if b is None:
            return
        if what == "summary" and self.bands_ok and self.n_bands.isValid():
            self._ensure_bands()                # the band set on screen, never a stale one
        data, name, filt = {"lsp": (b.lsp, b.lsp_name, "AutoLISP (*.lsp)"),
                            "summary": (self.summary_json(), b.summary_json_name, "JSON (*.json)"),
                            "plan": (b.plan_json, b.plan_json_name, "JSON (*.json)"),
                            "dxf": (b.dxf, b.dxf_name, "DXF (*.dxf)")}[what]
        if data:
            if what == "lsp":                       # the name typed at Save becomes the command
                p = self._save(data, name, filt, "export", rename=self.lsp_renamed)
            else:
                p = self._save(data, name, filt, "export")
            if p and what == "lsp":                 # v1.1 G4: the pending print record next to the .lsp
                self.after_lsp(Path(p), [Path(p)])

    def lsp_renamed(self, stem: str) -> tuple:
        """(the .lsp written for `stem`, "", stem), or (None, why, the legal form) — the Save dialog's name is the
        command AutoCAD is typed (two files saved under two names load side by side)."""
        bad = name_refusal(stem)
        if bad:
            return None, bad[0], bad[1]
        data = lsp_for_stem(self.plan, self.summary, stem)
        self.renamed_lsp = (stem, data)             # its print record names the stem (`after_lsp`)
        return data, "", stem

    def zip_renamed(self, stem: str) -> tuple:
        """The band zip for the name typed at Save: `<base>_bands.zip` holds `<base>_B1.lsp` … (`<base>` = the name
        without `_bands`), built again from the band inputs on screen; or (None, why, the legal form)."""
        base = stem[:-len("_bands")] if stem.endswith("_bands") else stem
        n = int(self._band_args[0]) if self._band_args else 0
        bad = name_refusal(base, n)
        if bad:
            return None, bad[0], bad[1] + "_bands"
        bb, _specs = build_band_set(plan_named(self.plan, base), self.summary, *self._band_args)
        if not bb.zip_bytes:
            return None, "; ".join(bb.errors) or "the band files could not be built", self.bands.zip_name[:-4]
        return bb.zip_bytes, "", stem

    # ------------------------------------------------------------------ v1.1 G4: the pending print record
    def _report_toggled(self, on: bool) -> None:
        """The saves say whether the report comes with them."""
        tail = " + <name>_report.pdf (the print report)"
        for b in (self.b_all, self.r_lsp.btn):
            t = b.toolTip().replace(tail, "")
            b.setToolTip(t + tail if on and t else t)

    def after_lsp(self, lsp: Path, files: list) -> Optional[Path]:
        """The .lsp is on disk: write `<name>.print_record.json` next to it (`cli.write_pending_record`, as the CLI
        does), then the report when asked.  A .lsp that is not this export's bytes (kept, not replaced) gets none."""
        b = self.bundle
        lsp = Path(lsp)
        renamed = getattr(self, "renamed_lsp", None)
        plan = self.plan
        try:
            on_disk = lsp.read_bytes()
            same = b is not None and b.lsp is not None and on_disk == b.lsp
            if not same and renamed and lsp.stem == renamed[0] and on_disk == renamed[1]:
                same, plan = True, plan_named(self.plan, renamed[0])     # saved under another name: that command
        except OSError:
            same = False
        if not same:
            self.record_banner.set("warn", A.esc(f"{lsp.name} in that folder is not this export's (it was kept, not "
                                                 "replaced) — no print record written."))
            self.record_banner.show()
            self.b_log.hide()
            return None
        try:
            from ..cli import write_pending_record
            files = [Path(f) for f in files if f and Path(f).is_file()]
            fn = getattr(self, "record_info", None)        # the window's: (sets, note) at the time of the save
            sets, note = fn() if callable(fn) else (self.record_sets, self.record_note)
            self.pending_path = write_pending_record(plan, self.plan.profile, files, lsp, design_note=note,
                                                     sets=sets or None)
        except Exception as exc:                    # the files stand; the record is said to be missing
            self.record_banner.set("warn", A.esc(f"The files are saved, but the print record could not be written "
                                                 f"({exc.__class__.__name__}: {exc})."))
            self.record_banner.show()
            self.b_log.hide()
            return None
        self.record_banner.set("ok", A.esc(f"Pending print record: {self.pending_path.name} — not logged yet. After "
                                           "printing, Log this print adds ONE row to your prints.csv (after you "
                                           "confirm it)."))
        self.b_log.show()
        self.record_banner.show()
        self.exported.emit(str(lsp), [str(f) for f in files])
        if self.report_box.isChecked():
            self.reportRequested.emit(str(lsp), [str(f) for f in files])
        return self.pending_path

    def _save_all(self) -> None:
        b = self.bundle
        if b is None:
            return
        if self.bands_ok and self.n_bands.isValid():
            self._ensure_bands()
        files = [(n, d) for n, d in ((b.lsp_name, b.lsp), (b.dxf_name, b.dxf), (b.plan_json_name, b.plan_json),
                                     (self.ref_name, self.ref_csv), (b.summary_json_name, self.summary_json()))
                 if n and d]
        if not (self.plan.columns or self.plan.paths):
            files = [(n, d) for n, d in files if n.endswith(".json")]
        stl = self.stl_now() if self.design is not None else None
        if stl:
            files.append((f"{self.plan.name}.stl", stl))
        if self.design is not None and self.bands is not None and self.bands.zip_bytes and self.bands_current():
            files += [(n, d) for n, d in zip_members(self.bands.zip_bytes)          # "the usual … bands" (A1)
                      if not n.endswith(("_plan.json", "_summary.json")) and n != self.ref_name]
        folder = self._save_folder(files, f"{self.plan.name}", "export")
        if folder and stl:
            self.designSaved.emit(str(folder))
        if folder and b.lsp_name and any(n == b.lsp_name for n, _ in files):     # v1.1 G4
            self.after_lsp(Path(folder) / b.lsp_name, [Path(folder) / n for n, _ in files])

    def _save_zip(self) -> None:
        if self._ensure_bands() and self.bands.zip_bytes:
            self._save(self.bands.zip_bytes, self.bands.zip_name, "ZIP (*.zip)", "export", rename=self.zip_renamed)

    def _save_bands_folder(self) -> None:
        if self._ensure_bands() and self.bands.zip_bytes:
            self._save_folder(zip_members(self.bands.zip_bytes), f"{self.plan.name}_bands", "export")

    def _save_runsheet(self) -> None:
        if not self._ensure_bands():
            return
        bb = self.bands
        if not bb:
            return
        name = f"{self.plan.name}_runsheet.md"
        data = None
        if bb.zip_bytes:
            data = next((d for n, d in zip_members(bb.zip_bytes) if n.endswith("_runsheet.md")), None)
        if data is None and bb.runsheet:
            data = bb.runsheet.encode("utf-8")
        if data:
            self._save(data, name, "Markdown (*.md)", "export")

    # ------------------------------------------------------------------ v1.6: Check a .prg
    def prg_predicted(self) -> int:
        """The design's predicted feature count (the .lsp header's, geometry only)."""
        b = self.bundle
        n = b.predicted_features if b is not None and b.predicted_features is not None else None
        return int(n if n is not None else self.plan.predicted_features())

    def prg_band_rows(self) -> list:
        """The band table's rows when the band files on screen are current (a .prg named …_B2 is band 2's)."""
        if self.bands_ok and self.bands is not None and self.bands.zip_bytes and self.bands_current():
            return [dict(r) for r in self.bands.rows]
        return []

    def _choose_prg(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        p, _ = QFileDialog.getOpenFileName(self, "Choose the .prg VMTools wrote", "",
                                           "VMTools program (*.prg);;All files (*)")
        if p:
            self.check_prg_file(p)

    def check_prg_file(self, path: str) -> None:
        """Read `path` in the background (`check_prg`) and say what it holds against this design; nothing is written."""
        self.prg_line.set("info", A.esc(f"Reading {Path(path).name}…"))
        self.prg_line.show()
        self.prg_detail.hide()
        self._bg.submit(self.slot("prg"), check_prg, str(path), self.prg_predicted(), bool(self.plan.cal_box_mm),
                        self.prg_band_rows(), on_done=self._got_prg,
                        on_error=lambda e, p=path: self._prg_failed(p, e))

    def _got_prg(self, res: PrgCheck) -> None:
        self.prg_result = res
        self.prg_line.set(res.status, A.esc(res.line))
        self.prg_line.setToolTip(f"{Path(res.path).name}: {res.n_features:,} features; expected {res.expected:,} "
                                 f"({res.predicted:,} predicted (est.)"
                                 + (" + 1 calibration box" if res.expected > res.predicted else "") + ")")
        self.prg_line.show()
        self.prg_detail.setText(res.detail)
        self.prg_detail.setVisible(bool(res.detail))

    def _prg_failed(self, path: str, exc: BaseException) -> None:
        self.prg_result = None
        self.prg_line.set("fail", A.esc(f"{Path(path).name} could not be read ({exc.__class__.__name__}: {exc})."))
        self.prg_line.show()
        self.prg_detail.hide()

    def _save_sheet(self) -> None:
        if self.sheet_png:
            self._save(self.sheet_png, f"{self.plan.name}_contact_sheet.png", "PNG image (*.png)", "export")

    def _browse_frames(self) -> None:
        d = self._pick_folder("Folder for the layer frames", self.frames_dir.text())
        if d:
            self.frames_dir.setText(str(d))

    def _frames_label(self) -> None:
        n = self.plan.n_layers
        step = int(self.step.value() or 1)
        n_out = 1 if self.fmt.currentText() == "mp4" else len(range(0, n, step))
        self.b_frames.setText(f"Save {n_out:,} file(s)")

    def _save_frames(self) -> None:
        folder = self.frames_dir.text().strip()
        if not folder:
            self._toast("fail", "Give a folder path first.")
            return
        fmt, step = self.fmt.currentText(), int(self.step.value() or 1)
        self.b_frames.setEnabled(False)
        self.b_frames.setText("Saving frames…")
        sw = self.sweep()

        def done(rep) -> None:
            self.b_frames.setEnabled(True)
            self._frames_label()
            self._toast("ok", f"Wrote {rep.n_files} file(s) to {Path(folder).expanduser()} — {rep.note}",
                        folder=Path(folder).expanduser())

        def fail(exc) -> None:
            self.b_frames.setEnabled(True)
            self._frames_label()
            self._toast("fail", f"save failed: {exc}")
        self._bg.submit(self.slot("frames"), sw.save, Path(folder).expanduser(), fmt=fmt, step=step, on_done=done,
                        on_error=fail)
