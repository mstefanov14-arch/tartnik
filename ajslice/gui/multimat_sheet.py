"""
ajslice.gui.multimat_sheet — interactive Multi-Material sheet (By-Height and By-Body).

Provides a theme-safe overlay Sheet for configuring, validating, previewing, slicing (with
cooperative cancellation), inspecting results, and exporting multi-material AutoLISP bundles.
"""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from contextlib import contextmanager

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..progress import Cancelled
from ..services import multimat as MM_SVC
from . import adapters as A
from . import tokens as T
from .sheets import Sheet
from .tasks import Background, JobCancelled
from .widgets import (
    Banner,
    Button,
    Card,
    CurrentStack,
    DataTable,
    IconButton,
    NumberField,
    RowsModel,
    SegmentedControl,
    StatusChip,
    StatusLine,
    WrapLabel,
    clear_layout,
    label,
    overline,
)

SP = T.SPACE

_HEIGHT_PREVIEW_COLS = [
    ("segment", "Seg", "mono"),
    ("profile", "Profile", "mono"),
    ("n_layers", "Layers", "int"),
    ("layer_height_um", "Layer (µm)", "num"),
    ("z_start_um", "Bottom (µm)", "num"),
    ("z_end_um", "Top (µm)", "num"),
    ("k_range", "Global layers", "mono"),
]

_FILES_COLS = [
    ("name", "File", "mono"),
    ("kind", "Type", "text"),
    ("size_text", "Size", "mono"),
]

_MOVE_RE = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
    r"(?:\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)))?\s*$"
)


def _fmt_size(n: int) -> str:
    return f"{n / 1024:,.1f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:,.2f} MB"


def prepare_design_stl(cand: Any, folder: Optional[Path] = None) -> tuple[Optional[Path], str, Optional[tuple]]:
    """(path, note, size µm) of an optimized design's STL — the bytes Export writes (`export.design_stl`: each body
    its own shell, checked to reopen like the design), under the name Export gives it (`<design>.stl`), in a new
    temporary folder (``folder``, made by the caller, else a new one): none of the user's folders is written (rule
    B-10).  Background work: no Qt here."""
    from . import design as D
    from .export import design_stl
    data, note = design_stl(cand)
    if data is None:
        return None, str(note or "the design has no mesh"), None
    folder = Path(folder) if folder is not None else Path(tempfile.mkdtemp(prefix="ajslice_mm_design_"))
    p = folder / f"{D.design_name(cand)}.stl"
    p.write_bytes(data)
    size = None
    try:
        from ..io.stl import load_mesh
        size = tuple(float(v) * 1000.0 for v in load_mesh(p).extents)
    except Exception:
        size = None
    return p, str(note or ""), size


def _badge_word(sev: str) -> str:
    s = str(sev or "info").lower()
    if s == "ok":
        return "PASS"
    if s == "warn":
        return "WARN"
    if s == "fail":
        return "FAIL"
    return "INFO"


class MultiMaterialSheet(Sheet):
    """Interactive sheet for by-height (``--segments``) and by-body (``--bodies``) multi-material slicing."""

    _progress_sig = Signal(object)
    sliceFinished = Signal(object)
    #: 1.9 (C2): a slice started for the main window (`request_height_run` / Regenerate) did not end in a result: why
    sliceFailed = Signal(str)
    #: 1.9 (C2): the user changed which ink prints what (segments, bodies, the method) — a shown result is older now
    assignmentChanged = Signal()

    def __init__(
        self,
        host: QWidget,
        *,
        app: Optional[Any] = None,
        mw: Optional[Any] = None,
        open_guide: Optional[Callable[[], Any]] = None,
    ) -> None:
        super().__init__(
            host,
            "Multi-material",
            width=900,
            subtitle="Configure and slice one STL with multiple inks by height or by body.",
            tall=True,
        )
        self._wb_quiet = 1                                # 1.9: no write-back while the sheet is being built
        self._wb_writing = False
        self._app = app if app is not None else (mw if mw is not None else (host.window() if host is not None else None))
        if open_guide is None and self._app is not None and callable(getattr(self._app, "open_help", None)):
            open_guide = lambda: self._app.open_help("multi")
        self._open_guide = open_guide

        self._own_bg: Optional[Background] = None
        self._bg = getattr(self._app, "bg", None)
        if self._bg is None:
            self._own_bg = Background(self)
            self._bg = self._own_bg

        self._presets: list[dict[str, Any]] = []
        try:
            self._presets = MM_SVC.available_presets()
        except Exception:
            self._presets = []
        self._default_preset = MM_SVC.default_preset_ref(self._main_preset())

        self._prep_info: Optional[MM_SVC.PreparedModelInfo] = None
        self._bodies_info: Optional[MM_SVC.BodiesInspection] = None
        self._outcome: Optional[MM_SVC.HeightSliceOutcome | MM_SVC.BodySliceOutcome] = None
        self._syncing_segments = False
        self._syncing_bodies = False
        self._running = False
        # what the sheet reads: {"kind": "design" | "file", "name", "path", "size_um", "key"} (None: nothing yet)
        self._source: Optional[dict[str, Any]] = None
        self._app_key: Any = None                         # the window's model / design the sheet last read
        self._design_dir: Optional[Path] = None           # the temporary folder of the design's STL
        self._pending_dirs: list[Path] = []               # folders of preparations not back yet (removed when dropped)
        self._auto_run = False                            # 1.9 (C3): a run asked for while the window's design is read
        self._zsep: Optional[tuple] = None                # 1.9: the window's (scale, z scale) when it scales Z apart

        self._progress_sig.connect(self._on_progress_event)

        # 1.9: an assignment the user changes here goes into the window's material map, one undo step once the edits
        # pause (and before a slice, and when the sheet closes) — `write_back`
        self._wb_timer = QTimer(self)
        self._wb_timer.setSingleShot(True)
        self._wb_timer.setInterval(600)
        self._wb_timer.timeout.connect(self.write_back)
        self.assignmentChanged.connect(self._wb_schedule)

        self._build_ui()
        self._seed_default_segments()
        self._refresh_from_app(only_if_empty=True)
        self._update_cli_command()
        self._follow_settings()
        self._wb_quiet = 0

    def _main_preset(self) -> Optional[str]:
        """The preset the main window has now (its settings panel), or None without a window."""
        settings_panel = getattr(self._app, "settings", None)
        nozzle = getattr(settings_panel, "nozzle", None)
        if not callable(nozzle):
            return None
        try:
            n = nozzle()
        except Exception:
            return None
        return None if n is None else str(n)

    def _add_preset_items(self, combo: QComboBox) -> None:
        """One item per preset; its tooltip gives the preset's three values, "—" for one the table lacks."""
        for p in self._presets:
            combo.addItem(p["id"], p["id"])
            combo.setItemData(combo.count() - 1, MM_SVC.preset_values_text(p), Qt.ItemDataRole.ToolTipRole)

    # ------------------------------------------------------------------ UI build
    def _build_ui(self) -> None:
        # Mode switcher
        mode_row = QHBoxLayout()
        mode_row.setSpacing(SP["sm"])
        mode_row.addWidget(overline("Method"))
        self.mode_ctrl = SegmentedControl(
            [
                ("height", "By height", "layers", "Stack inks from the build plate upward"),
                ("body", "By body", "box", "Assign inks to separate closed mesh bodies"),
            ],
            current="height",
        )
        self.mode_ctrl.changed.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_ctrl)
        mode_row.addStretch(1)
        self.body.addLayout(mode_row)

        # Model & transform card
        model_card = Card("Model & transform")
        file_row = QHBoxLayout()
        file_row.setSpacing(SP["xs"])
        self.stl_edit = QLineEdit(model_card)
        self.stl_edit.setPlaceholderText("Select an STL mesh file…")
        self.stl_edit.editingFinished.connect(self._on_model_inputs_changed)
        self.browse_btn = Button("Browse…", "secondary", icon_name="folder-open", tooltip="Choose an STL file")
        self.browse_btn.clicked.connect(self._browse_stl)
        self.use_loaded_btn = Button(
            "Use loaded STL",
            "secondary",
            icon_name="box",
            tooltip="Read the window's model: its optimized design when there is one, else the model as it is on "
                    "screen (turned, a project's copy or never saved too) at the window's size",
        )
        self.use_loaded_btn.clicked.connect(lambda: self._refresh_from_app(only_if_empty=False))
        self.load_model_btn = Button("Inspect", "secondary", icon_name="scan", tooltip="Read STL dimensions and bodies")
        self.load_model_btn.clicked.connect(self.inspect_current_model)
        file_row.addWidget(self.stl_edit, 1)
        file_row.addWidget(self.browse_btn)
        file_row.addWidget(self.use_loaded_btn)
        file_row.addWidget(self.load_model_btn)
        model_card.body.addLayout(file_row)

        tgrid = QGridLayout()
        tgrid.setHorizontalSpacing(SP["sm"])
        tgrid.setVerticalSpacing(SP["xs"])

        self.height_field = NumberField(
            minimum=0.001,
            maximum=100000.0,
            step=10.0,
            decimals=3,
            optional=True,
            placeholder="As loaded",
            unit="µm",
            parent=model_card,
        )
        self.height_field.setToolTip("Optional target model height in µm (leave blank to use scale or mesh size)")
        self.height_field.valueEdited.connect(lambda _v: self._user_size())

        self.scale_field = NumberField(
            minimum=0.0001,
            maximum=1000.0,
            step=0.1,
            decimals=4,
            optional=True,
            placeholder="1.0",
            unit="×",
            parent=model_card,
        )
        self.scale_field.setToolTip("Optional uniform scale factor (cannot be combined with target height)")
        self.scale_field.valueEdited.connect(lambda _v: self._user_size())

        self.center_chk = QCheckBox("Center XY", model_card)
        self.center_chk.setChecked(True)
        self.center_chk.toggled.connect(lambda _c: self._on_model_inputs_changed())

        self.name_edit = QLineEdit(model_card)
        self.name_edit.setPlaceholderText("AutoLISP part name")
        self.name_edit.setToolTip("Command stem for generated AutoLISP files (letters, digits, underscore)")
        self.name_edit.textChanged.connect(lambda _t: self._on_name_changed())

        tgrid.addWidget(label("Target height", "muted"), 0, 0)
        tgrid.addWidget(self.height_field, 0, 1)
        tgrid.addWidget(label("Scale", "muted"), 0, 2)
        tgrid.addWidget(self.scale_field, 0, 3)
        tgrid.addWidget(self.center_chk, 0, 4)
        tgrid.addWidget(label("Part name", "muted"), 0, 5)
        tgrid.addWidget(self.name_edit, 0, 6)
        tgrid.setColumnStretch(1, 1)
        tgrid.setColumnStretch(3, 1)
        tgrid.setColumnStretch(6, 2)
        model_card.body.addLayout(tgrid)

        self.source_lbl = WrapLabel("", "caption", parent=model_card)
        self.source_lbl.hide()
        model_card.body.addWidget(self.source_lbl)
        self.model_banner = Banner("info", "Select an STL file or click Use loaded STL.", parent=model_card)
        model_card.body.addWidget(self.model_banner)
        self.body.addWidget(model_card)

        # Mode stack (By-Height / By-Body)
        self.mode_stack = CurrentStack(self)
        self.height_panel = self._build_height_panel()
        self.body_panel = self._build_body_panel()
        self.mode_stack.addWidget(self.height_panel)
        self.mode_stack.addWidget(self.body_panel)
        self.body.addWidget(self.mode_stack)

        # Execution controls
        exec_card = Card("Execution")
        exec_row = QHBoxLayout()
        exec_row.setSpacing(SP["sm"])
        self.run_btn = Button("Slice Multi-Material", "primary", icon_name="play")
        self.run_btn.clicked.connect(self.start_slice)
        self.cancel_btn = Button("Cancel", "danger", icon_name="x")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_slice)
        self.progress_bar = QProgressBar(exec_card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_lbl = label("Ready", "caption", parent=exec_card)
        exec_row.addWidget(self.run_btn)
        exec_row.addWidget(self.cancel_btn)
        exec_row.addWidget(self.progress_bar, 1)
        exec_row.addWidget(self.progress_lbl)
        exec_card.body.addLayout(exec_row)

        # The process values every ink is sliced at: the window's confirmed ones (Settings), else each ink's preset —
        # one line, and a button to Settings (no second copy of a value here)
        proc_row = QHBoxLayout()
        proc_row.setSpacing(SP["sm"])
        self.process_lbl = WrapLabel("", "caption", parent=exec_card)
        self.settings_btn = Button("Change in Settings…", "secondary", icon_name="settings-2",
                                   tooltip="Close this sheet and open Settings at the critical angle, arc diameter "
                                           "and layer height; the sheet uses the values confirmed there")
        self.settings_btn.clicked.connect(self._open_settings)
        self.settings_btn.setVisible(callable(getattr(self._app, "review_values", None)))
        proc_row.addWidget(self.process_lbl, 1)
        proc_row.addWidget(self.settings_btn, 0, Qt.AlignmentFlag.AlignTop)
        exec_card.body.addLayout(proc_row)

        # A used preset that lacks a value: where the number comes from, and the user's yes before slicing
        self.values_banner = Banner("warn", "", parent=exec_card)
        self.values_banner.hide()
        exec_card.body.addWidget(self.values_banner)
        self.assume_chk = QCheckBox("", exec_card)
        self.assume_chk.setToolTip("The command line slices this preset at this value; tick to slice with it here")
        self.assume_chk.hide()
        exec_card.body.addWidget(self.assume_chk)
        self._gap_key: tuple = ()

        self.run_banner = Banner("info", "", parent=exec_card)
        self.optimize_btn = Button("Optimize for AJ…", "primary", icon_name="scaling",
                                   tooltip="Redesign the model so it prints, then give inks to the parts of that design")
        self.optimize_btn.clicked.connect(self._optimize_first)
        self.optimize_btn.hide()
        self.run_banner.add_action(self.optimize_btn)
        self.run_banner.finish_actions()
        self.run_banner.hide()
        exec_card.body.addWidget(self.run_banner)
        self.body.addWidget(exec_card)

        # Results card
        self.results_card = Card("Results & outputs")
        self.checks_host = QWidget(self.results_card)
        self.checks_lay = QVBoxLayout(self.checks_host)
        self.checks_lay.setContentsMargins(0, 0, 0, 0)
        self.checks_lay.setSpacing(4)
        self.results_card.body.addWidget(overline("Checks & interfaces"))
        self.results_card.body.addWidget(self.checks_host)

        self.results_card.body.addWidget(overline("Generated files"))
        self.files_model = RowsModel(_FILES_COLS, [])
        self.files_table = DataTable(self.files_model, self.results_card, stretch_col=0, sortable=False)
        self.files_table.setMinimumHeight(110)
        self.files_table.setMaximumHeight(170)
        self.results_card.body.addWidget(self.files_table)

        self.results_card.body.addWidget(overline("Run sheet"))
        self.runsheet_edit = QPlainTextEdit(self.results_card)
        self.runsheet_edit.setProperty("role", "log")
        self.runsheet_edit.setReadOnly(True)
        self.runsheet_edit.setMinimumHeight(140)
        self.runsheet_edit.setPlaceholderText("Slice to generate the multi-material run sheet.")
        self.results_card.body.addWidget(self.runsheet_edit)

        # rule U-1: the command line is not shown in the sheet; Copy CLI puts it on the clipboard
        cli_row = QHBoxLayout()
        cli_row.setSpacing(SP["xs"])
        self.cli_edit = QLineEdit(self.results_card)
        self.cli_edit.setReadOnly(True)
        self.cli_edit.setProperty("role", "number")
        self.cli_edit.hide()
        self.copy_cli_btn = Button("Copy CLI", "secondary", icon_name="file-code",
                                   tooltip="Copy the same job as a command line, for a script")
        self.copy_cli_btn.clicked.connect(self._copy_cli_command)
        cli_row.addWidget(self.cli_edit, 1)
        cli_row.addWidget(self.copy_cli_btn)
        cli_row.addStretch(1)
        self.results_card.body.addLayout(cli_row)

        self.body.addWidget(self.results_card)
        self._set_results_empty()

        # Footer buttons
        foot = self.use_footer()
        self.export_folder_btn = Button("Export Folder…", "secondary", icon_name="folder", tooltip="Save all files to a folder")
        self.export_folder_btn.setEnabled(False)
        self.export_folder_btn.clicked.connect(self.export_folder)
        self.export_zip_btn = Button("Export ZIP…", "secondary", icon_name="archive", tooltip="Save bundle as a ZIP archive")
        self.export_zip_btn.setEnabled(False)
        self.export_zip_btn.clicked.connect(self.export_zip)
        self.help_btn = Button("Help (multi)", "secondary", icon_name="book-open", tooltip="Open multi-material guide")
        self.help_btn.clicked.connect(self._open_help_topic)
        self.close_btn = Button("Close", "primary")
        self.close_btn.clicked.connect(self.close_sheet)
        foot.addWidget(self.export_folder_btn)
        foot.addWidget(self.export_zip_btn)
        foot.addWidget(self.help_btn)
        foot.addStretch(1)
        foot.addWidget(self.close_btn)

    def _build_height_panel(self) -> QWidget:
        card = Card("By height: segments, bottom to top")

        spec_row = QHBoxLayout()
        spec_row.setSpacing(SP["xs"])
        spec_row.addWidget(label("Spec", "muted"))
        self.segments_edit = QLineEdit(card)
        self.segments_edit.setPlaceholderText("e.g. 300-LFP:10,300:top")
        self.segments_edit.setToolTip("Comma-separated segments: <profile>:<layers | <x>um | top>")
        self.segments_edit.textChanged.connect(self._on_segments_text_edited)
        self.add_seg_btn = Button("Add segment", "secondary", icon_name="plus", tooltip="Append a segment row")
        self.add_seg_btn.clicked.connect(self._add_segment_row)
        spec_row.addWidget(self.segments_edit, 1)
        spec_row.addWidget(self.add_seg_btn)
        card.body.addLayout(spec_row)

        self.segments_table = QTableWidget(0, 4, card)
        self.segments_table.setHorizontalHeaderLabels(["#", "Profile", "Amount (layers / µm / top)", ""])
        hh = self.segments_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.segments_table.verticalHeader().setVisible(False)
        self.segments_table.setMinimumHeight(110)
        self.segments_table.setMaximumHeight(190)
        card.body.addWidget(self.segments_table)

        self.height_status_banner = Banner("info", "Load an STL to preview layer bands.", parent=card)
        card.body.addWidget(self.height_status_banner)

        self.height_preview_model = RowsModel(_HEIGHT_PREVIEW_COLS, [])
        self.height_preview_table = DataTable(self.height_preview_model, card, stretch_col=1, sortable=False)
        self.height_preview_table.setMinimumHeight(100)
        self.height_preview_table.setMaximumHeight(170)
        card.body.addWidget(self.height_preview_table)

        self.height_notes_lbl = WrapLabel("", "caption", parent=card)
        self.height_notes_lbl.setProperty("uiText", "detail")
        self.height_notes_lbl.hide()
        card.body.addWidget(self.height_notes_lbl)
        return card

    def _build_body_panel(self) -> QWidget:
        card = Card("By body: inks and moves")

        top_row = QHBoxLayout()
        top_row.setSpacing(SP["xs"])
        self.inspect_bodies_btn = Button(
            "Inspect Bodies",
            "secondary",
            icon_name="scan",
            tooltip="Detect closed bodies in the STL",
        )
        self.inspect_bodies_btn.clicked.connect(self.inspect_bodies)
        top_row.addWidget(self.inspect_bodies_btn)
        top_row.addSpacing(SP["sm"])
        top_row.addWidget(label("Default profile", "muted"))
        self.default_profile_combo = QComboBox(card)
        self.default_profile_combo.setEditable(True)
        self.default_profile_combo.addItem("(None)", "")
        self._add_preset_items(self.default_profile_combo)
        self.default_profile_combo.setToolTip("Optional fallback profile for any body without an explicit assignment")
        self.default_profile_combo.currentTextChanged.connect(lambda _t: self._on_body_controls_changed())
        top_row.addWidget(self.default_profile_combo, 1)
        card.body.addLayout(top_row)

        self.bodies_table = QTableWidget(0, 7, card)
        self.bodies_table.setHorizontalHeaderLabels(
            ["Body", "Closed", "Size (µm)", "Z span (µm)", "Volume (µm³)", "Profile", "Move dx, dy, dz (µm)"]
        )
        bhh = self.bodies_table.horizontalHeader()
        bhh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        bhh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        bhh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        bhh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        bhh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        bhh.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        bhh.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.bodies_table.verticalHeader().setVisible(False)
        self.bodies_table.setMinimumHeight(140)
        self.bodies_table.setMaximumHeight(230)
        card.body.addWidget(self.bodies_table)

        self.left_out_lbl = WrapLabel("", "caption", parent=card)
        self.left_out_lbl.hide()
        card.body.addWidget(self.left_out_lbl)
        # 1.9 (C4): where the inks come from when the window's material map gives them
        self.map_lbl = WrapLabel("", "caption", parent=card)
        self.map_lbl.hide()
        card.body.addWidget(self.map_lbl)
        self.body_status_banner = Banner("info", "Click Inspect Bodies to detect bodies in the STL.", parent=card)
        card.body.addWidget(self.body_status_banner)
        return card

    # ------------------------------------------------------------------ state & app integration
    def current_mode(self) -> str:
        return self.mode_ctrl.current()

    def set_mode(self, mode: str) -> None:
        m = "body" if mode == "body" else "height"
        self.mode_ctrl.set_current(m, emit=True)

    def _on_mode_changed(self, key: str) -> None:
        self.assignmentChanged.emit()
        self.mode_stack.setCurrentWidget(self.body_panel if key == "body" else self.height_panel)
        if key == "body" and self._bodies_info is None and self.stl_edit.text().strip():
            self.inspect_bodies()
        elif key == "height" and self._prep_info is None and self.stl_edit.text().strip():
            self.inspect_current_model()
        self._update_cli_command()

    def _current_settings(self) -> dict[str, Any]:
        settings_panel = getattr(self._app, "settings", None)
        if settings_panel is not None and callable(getattr(settings_panel, "state", None)):
            try:
                # the window's SettingsState fields, as the main slice reads them: outlines only = no fill, the
                # calibration square = `cal` (10 mm or None), the fillet toggle = `square_fillets`
                st = settings_panel.state()
                return MM_SVC.default_slice_settings(
                    fill="none" if getattr(st, "outline_only", False) else "auto",
                    passes=int(getattr(st, "passes", 1) or 1),
                    cal_box=getattr(st, "cal", None) is not None,
                    keep_fillets=not bool(getattr(st, "square_fillets", True)),
                    thin=str(getattr(st, "thin", "widen") or "widen"),
                    growth=str(getattr(st, "growth", "auto") or "auto"),
                    order=str(getattr(st, "order", "nearest") or "nearest"),
                    edge=str(getattr(st, "edge", "auto") or "auto"),
                )
            except Exception:
                pass
        return MM_SVC.default_slice_settings()

    def _reference_set(self) -> bool:
        """Settings › *Reference pillar and wall*: one reference set per file, as the main export adds it."""
        return self._switches()["reference_set"]

    def _switches(self) -> dict[str, bool]:
        """Settings' switches put on every file after the checks, as the main slice does: the reference pillar and
        wall, and the print order's *Alternate path start ends* and *Lead-in on closed loops*."""
        out = {"reference_set": False, "alternate_starts": False, "lead_in": False}
        settings_panel = getattr(self._app, "settings", None)
        if settings_panel is not None and callable(getattr(settings_panel, "state", None)):
            try:
                st = settings_panel.state()
                out = {k: bool(getattr(st, k, False)) for k in out}
            except Exception:
                pass
        return out

    def _window_values(self) -> dict[str, float]:
        """The critical angle, arc diameter and layer height the window's Settings show as confirmed (ticked "These are
        my values", or changed there): every ink is sliced at them, as the command line is given them.  {} without a
        window or with none confirmed: each ink's own preset values."""
        settings_panel = getattr(self._app, "settings", None)
        if settings_panel is None or not callable(getattr(settings_panel, "state", None)):
            return {}
        try:
            st = settings_panel.state()
            prof = getattr(st, "prof", None)
            if prof is None:
                return {}
            mine = set(getattr(prof, "user_supplied", ()) or ())
            if getattr(st, "confirmed", False):
                mine |= set(MM_SVC.MM.USER_VALUE_FIELDS)
            out = {}
            for f in MM_SVC.MM.USER_VALUE_FIELDS:
                v = getattr(prof, f, None)
                if f in mine and v is not None:
                    out[f] = float(v)
            return MM_SVC.MM.user_values(out)
        except Exception:
            return {}

    #: the one line is a caption: one line of at most this many characters (the app's text rule)
    _LINE_MAX = 100

    def _values_line(self, values: dict[str, float]) -> tuple[str, str]:
        """(the one line, its tooltip): which process values every ink is sliced at, and where they come from."""
        words = {"critical_angle_deg": ("critical angle", "angle", "°"), "arc_diameter_um": ("arc diameter", "arc", " µm"),
                 "layer_height_um": ("layer height", "layer", " µm")}
        order = list(MM_SVC.MM.USER_VALUE_FIELDS)
        rest = [words[f][0] for f in order if f not in values]
        if not values:
            return ("Process values: each ink's own preset. Confirm yours in Settings to use them for every ink.",
                    "No critical angle, arc diameter or layer height is confirmed in Settings: every ink is sliced "
                    "at its own preset's values.")

        def mine(i: int) -> str:
            return ", ".join(f"{words[f][i]} {values[f]:g}{words[f][2]}" for f in order if f in values)
        tail = (f"; {', '.join(rest)} from each ink's preset" if rest else "") + "."
        short = (f"; {', '.join(rest)} per ink preset" if rest else "") + "."
        tiny = (f"; {', '.join(words[f][1] for f in order if f not in values)} per ink preset" if rest else "") + "."
        tip = ("Every ink is sliced at the values Settings show as confirmed (yours): " + mine(0)
               + (f". The {' and '.join(rest)} {'is' if len(rest) == 1 else 'are'} each ink's own preset value"
                  if rest else "") + ". Change them in Settings.")
        for line in (f"Every ink is sliced at your values: {mine(0)}{tail}", f"Every ink at your values: {mine(0)}{tail}",
                     f"Every ink at your values: {mine(0)}{short}", f"Every ink at your values: {mine(1)}{tiny}"):
            if len(line) <= self._LINE_MAX:
                return line, tip
        return line[: self._LINE_MAX - 1] + "…", tip

    def _follow_settings(self) -> None:
        """The line and the checks follow Settings while the sheet is open (a value confirmed or changed there)."""
        self._settings_sig = None
        self._settings_stale = False
        sig = getattr(getattr(self._app, "settings", None), "changed", None)
        if sig is not None and callable(getattr(sig, "connect", None)):
            try:
                sig.connect(self._on_window_settings_changed)
                self._settings_sig = sig
            except Exception:
                self._settings_sig = None

    def _on_window_settings_changed(self) -> None:
        """Settings changed: the line, the preview and the checks follow now when the sheet is open, else when it
        opens (no work on a closed sheet).  A slice already running keeps the values it started with."""
        if not self.isVisible():
            self._settings_stale = True
            return
        self._settings_stale = False
        self._update_height_preview()
        self._update_body_validation()
        self._update_cli_command()

    def _open_settings(self) -> None:
        """*Change in Settings…*: close the sheet and open Settings at the three values (the window's own review)."""
        fn = getattr(self._app, "review_values", None)
        self.close_sheet()
        if callable(fn):
            fn()

    # ------------------------------------------------------------------ what the sheet reads: the design or the file
    def _window_design(self) -> Any:
        """The optimized design the window holds (Use this design: in memory, or exported and still the current
        design), None when it holds none or the user discarded it."""
        app = self._app
        model = getattr(app, "model", None)
        cand = getattr(model, "candidate", None)
        if cand is not None:
            return cand
        for ps in (getattr(app, "ps", None), (getattr(app, "_plans", None) or {}).get("stl")
                   if isinstance(getattr(app, "_plans", None), dict) else None):
            opt = getattr(ps, "optimized", None) or {}
            if opt.get("candidate") is not None and not opt.get("discarded"):
                return opt["candidate"]
        return None

    def _window_key(self) -> Any:
        cand = self._window_design()
        if cand is not None:
            return ("design", id(cand))
        model = getattr(self._app, "model", None)
        path = getattr(model, "path", None)
        if not path:
            return None
        from .model_source import model_kind
        kind = model_kind(model)
        # 1.9 (C1): a turned, embedded or never-saved model is told apart by its hash (its path is no file)
        return ("file", str(path)) if kind == "file" else (kind, str(getattr(model, "sha", "") or path))

    def open_sheet(self) -> None:
        """Opening the sheet reads what the window holds now when that changed since the sheet last read it (an
        optimized design made after the sheet was first opened replaces the file), and the material map when it
        changed since the sheet last read it (1.9, C4)."""
        key = self._window_key()
        if key is not None and key != self._app_key:
            self._refresh_from_app(only_if_empty=False)
        mm = self._material_map()
        if mm is not None and mm.to_dict() != getattr(self, "_map_seen", None):
            self.apply_material_map()
        super().open_sheet()
        if getattr(self, "_settings_stale", False):        # Settings changed while the sheet was closed
            self._on_window_settings_changed()

    def _drop_design_dir(self, *, pending: bool = False) -> None:
        if pending:
            for d in self._pending_dirs:
                shutil.rmtree(d, ignore_errors=True)
            self._pending_dirs = []
        if self._design_dir is not None:
            shutil.rmtree(self._design_dir, ignore_errors=True)
            self._design_dir = None


    def _show_source(self) -> None:
        """The one line that says what the sheet reads."""
        src = self._source
        if src is None or str(src.get("path")) != self.stl_edit.text().strip():
            if self.stl_edit.text().strip():
                self.source_lbl.setText(f"Reading the file {Path(self.stl_edit.text().strip()).name}.")
                self.source_lbl.show()
            else:
                self.source_lbl.hide()
            return
        if src["kind"] == "design":
            sz = src.get("size_um")
            dims = f" ({sz[0]:,.0f} × {sz[1]:,.0f} × {sz[2]:,.0f} µm)" if sz else ""
            self.source_lbl.setText(f"Reading the optimized design {src['name']}{dims}.")
            self.source_lbl.setToolTip("Its parts as Export writes them, at the design's own size.")
        elif src["kind"] in ("turned", "embedded", "memory"):         # 1.9 (C1): the window's model, no Browse
            from .model_source import KIND_WORDS
            self.source_lbl.setText(f"Reading {KIND_WORDS[src['kind']]}: {src['name']}, at the window's size.")
            self.source_lbl.setToolTip("The model the window holds, as it is on screen — no file to choose. Browse… "
                                       "reads a different file.")
        else:
            self.source_lbl.setText("Reading the original file as opened (the window holds no optimized design).")
        self.source_lbl.show()

    def _show_zsep(self) -> None:
        """1.9: the refusal of a size scaled apart in Z, said before Slice is pressed (and taken back once it no
        longer holds); Copy CLI is off meanwhile (its command would slice another shape)."""
        zsep = self.zsep_refusal()
        if zsep:
            self.optimize_btn.hide()
            self.run_banner.set("fail", A.esc(zsep))
            self.run_banner.show()
        elif getattr(self, "_zsep_shown", False):
            self.run_banner.hide()
        self._zsep_shown = bool(zsep)
        if hasattr(self, "copy_cli_btn"):
            self.copy_cli_btn.setEnabled(not zsep)
            self.copy_cli_btn.setToolTip(zsep or "Copy the same job as a command line, for a script")

    def _got_design(self, res: tuple, name: str, key: Any) -> None:
        """The design's STL is ready: the sheet reads it at ×1 (the design's own size)."""
        path, note, size = res
        keep = Path(path).parent if path is not None else None
        for d in self._pending_dirs:                      # a superseded preparation's folder goes too
            if d != keep:
                shutil.rmtree(d, ignore_errors=True)
        self._pending_dirs = []
        if path is None:
            self.model_banner.set("fail", A.esc(f"The optimized design cannot be read: {note}"))
            return
        self._drop_design_dir()
        self._design_dir = keep
        self.stl_edit.setText(str(path))
        try:
            self.name_edit.setText(MM_SVC.derived_name(path))
        except Exception:
            pass
        self.height_field.setValue(None)                     # the design at its own size (×1)
        self.scale_field.setValue(None)
        self._prep_info = None
        self._bodies_info = None
        self._source = {"kind": "design", "name": name, "path": str(path), "size_um": size, "key": key}
        self.inspect_current_model()
        if self._auto_run:                                # 1.9 (C3): the run asked for while the design was read
            why = self._auto_start()
            if why:
                self.sliceFailed.emit(why)

    def reading_design(self) -> bool:
        """The sheet reads the window's optimized design now."""
        src = self._source
        return bool(src and src["kind"] == "design" and str(src["path"]) == self.stl_edit.text().strip())

    def reading_window_model(self) -> bool:
        """1.9 (C1): the sheet reads the window's model now (the file as opened, or the model as on screen)."""
        src = self._source
        return bool(src and src["kind"] != "design" and str(src["path"]) == self.stl_edit.text().strip())

    #: 1.9: the one line said (and the slice refused) when the window's size scales the height on its own
    ZSEP_LINE = ("The window's size scales the height on its own (Fit in a box); this tool scales every side alike, so "
                 "it would slice another shape. Choose Height or Scale under Size, or type a height or scale here.")

    def _window_size(self) -> None:
        """The window's size for its model: a height, or a scale other than ×1 (none: as loaded).  1.9: a fit with the
        height scaled separately (`SizeChoice.z_scale`) is not taken as a uniform scale — the multi-material command
        scales every side alike, so the sheet says so and refuses to slice (`zsep_refusal`) until a size of the
        user's own is typed here or the window's size changes."""
        self._zsep = None
        model_card = getattr(self._app, "model_card", None)
        settings_panel = getattr(self._app, "settings", None)
        if model_card is not None and callable(getattr(model_card, "size_choice", None)):
            try:
                prof = getattr(settings_panel.state(), "prof", None) if settings_panel is not None else None
                if prof is not None:
                    sc = model_card.size_choice(prof)
                    if getattr(sc, "z_scale", None) is not None:
                        self._zsep = (float(sc.scale), float(sc.z_scale))
                        self.height_field.setValue(None)
                        self.scale_field.setValue(None)
                    elif getattr(sc, "height_mm", None) and not getattr(sc, "scale", None):
                        self.height_field.setValue(float(sc.height_mm) * 1000.0)
                        self.scale_field.setValue(None)
                    elif getattr(sc, "scale", None) and abs(float(sc.scale) - 1.0) > 1e-9:
                        self.scale_field.setValue(float(sc.scale))
                        self.height_field.setValue(None)
            except Exception:
                pass

    def _got_window_model(self, res: Any, key: Any) -> None:
        """1.9 (C1): the window's turned, embedded or never-saved model is in a file: the sheet reads it at the
        window's size (no Browse)."""
        keep = Path(res.path).parent if res is not None and res.written else None
        for d in self._pending_dirs:
            if d != keep:
                shutil.rmtree(d, ignore_errors=True)
        self._pending_dirs = []
        if key != self._window_key():                     # the window's model changed while it was written
            if keep is not None:
                shutil.rmtree(keep, ignore_errors=True)
            return
        self._drop_design_dir()
        self._design_dir = keep
        self.stl_edit.setText(str(res.path))
        try:
            self.name_edit.setText(MM_SVC.derived_name(res.path))
        except Exception:
            pass
        self.height_field.setValue(None)
        self.scale_field.setValue(None)
        self._window_size()
        self._prep_info = None
        self._bodies_info = None
        self._source = {"kind": res.kind, "name": res.name, "path": str(res.path), "size_um": None, "key": key}
        self.inspect_current_model()

    def _refresh_from_app(self, *, only_if_empty: bool) -> None:
        if only_if_empty and self.stl_edit.text().strip():
            return
        self._app_key = self._window_key()
        cand = self._window_design()
        if cand is not None:
            from . import design as D
            name = D.design_name(cand)
            self.source_lbl.setText(f"Reading the optimized design {name}: preparing its parts…")
            self.source_lbl.show()
            key = self._app_key
            folder = Path(tempfile.mkdtemp(prefix="ajslice_mm_design_"))
            self._pending_dirs.append(folder)
            self._bg.submit("multimat_design", prepare_design_stl, cand, folder,
                            on_done=lambda res, name=name, key=key: self._got_design(res, name, key),
                            on_error=lambda exc: self.model_banner.set(
                                "fail", A.esc(f"The optimized design cannot be read: {exc}")))
            return
        model = getattr(self._app, "model", None)
        if model is None:
            return
        path = getattr(model, "path", None)
        if not path:
            return
        from .model_source import KIND_WORDS, model_file, model_kind
        kind = model_kind(model)
        if kind != "file":
            # 1.9 (C1): a turned model, a project's embedded copy or a model never saved has no file of its own: it is
            # written to a temporary file (the window's mesh, or the embedded bytes as they are) and read from there
            key = self._app_key
            self.source_lbl.setText(f"Reading {KIND_WORDS[kind]}: preparing it…")
            self.source_lbl.show()
            folder = Path(tempfile.mkdtemp(prefix="ajslice_mm_model_"))
            self._pending_dirs.append(folder)
            self._bg.submit("multimat_model", model_file, model, folder,
                            on_done=lambda res, key=key: self._got_window_model(res, key),
                            on_error=lambda exc: self.model_banner.set(
                                "fail", A.esc(f"The window's model cannot be read: {exc}")))
            return
        self.stl_edit.setText(str(path))
        if not self.name_edit.text().strip():
            try:
                self.name_edit.setText(MM_SVC.derived_name(path))
            except Exception:
                pass
        self._window_size()
        self._source = {"kind": "file", "name": Path(str(path)).name, "path": str(path), "size_um": None,
                        "key": self._app_key}
        self._prep_info = None
        self._bodies_info = None
        self._show_source()
        self.inspect_current_model()

    def _browse_stl(self) -> None:
        dialogs = getattr(self._app, "dialogs", None)
        start = str(Path(self.stl_edit.text().strip()).parent) if self.stl_edit.text().strip() else str(Path.home())
        filt = "Meshes (*.stl *.obj *.ply *.off);;All files (*)"
        if dialogs is not None and callable(getattr(dialogs, "open_path", None)):
            picked = dialogs.open_path("Select STL model", start, filt)
        else:
            picked, _ = QFileDialog.getOpenFileName(self, "Select STL model", start, filt)
        if picked:
            self.set_stl_path(picked)

    def set_stl_path(self, stl_path: str | Path) -> None:
        self._zsep = None
        self.stl_edit.setText(str(stl_path))
        try:
            self.name_edit.setText(MM_SVC.derived_name(stl_path))
        except Exception:
            pass
        self._prep_info = None
        self._bodies_info = None
        self.inspect_current_model()

    def _transform_args(self) -> tuple[Optional[float], Optional[float], bool, Optional[str]]:
        if not self.height_field.isValid():
            return None, None, self.center_chk.isChecked(), f"Target height: {self.height_field.message()}"
        if not self.scale_field.isValid():
            return None, None, self.center_chk.isChecked(), f"Scale: {self.scale_field.message()}"
        h_um = self.height_field.value()
        sc = self.scale_field.value()
        if h_um is not None and sc is not None:
            return None, None, self.center_chk.isChecked(), "Enter target height or scale, not both."
        tgt_mm = None if h_um is None else float(h_um) / 1000.0
        scale = None if sc is None else float(sc)
        return tgt_mm, scale, self.center_chk.isChecked(), None

    def _user_size(self) -> None:
        """A height or scale typed here: the user's own uniform size (the window's separate height no longer holds)."""
        self._zsep = None
        self._on_model_inputs_changed()

    def zsep_refusal(self) -> Optional[str]:
        """1.9: why the sheet does not slice the window's model at the window's size — that size scales the height on
        its own (Fit in a box), which the multi-material command cannot do — else None."""
        if self._zsep is None or not self.reading_window_model():
            return None
        return self.ZSEP_LINE

    def _on_model_inputs_changed(self) -> None:
        self._prep_info = None
        self._bodies_info = None
        if self.stl_edit.text().strip():
            self.inspect_current_model()
        else:
            self._update_height_preview()
            self._update_cli_command()

    def _on_name_changed(self) -> None:
        self._update_height_preview()
        self._update_body_validation()
        self._update_cli_command()

    def inspect_current_model(self) -> None:
        self._show_source()
        self._show_zsep()
        raw = self.stl_edit.text().strip()
        if not raw:
            self.model_banner.set("info", "Select an STL file or click Use loaded STL.")
            self._update_height_preview()
            self._update_cli_command()
            return
        tgt_mm, sc, center, err = self._transform_args()
        if err:
            self.model_banner.set("fail", A.esc(err))
            self._update_cli_command()
            return
        p = Path(raw)
        if not p.is_file():
            self.model_banner.set("fail", A.esc(f"STL file not found: {p}"))
            self._update_cli_command()
            return
        if not self.name_edit.text().strip():
            try:
                self.name_edit.setText(MM_SVC.derived_name(p))
            except Exception:
                pass
        if self.current_mode() == "body":
            self.inspect_bodies()
            return
        try:
            info = MM_SVC.load_prepared_model(p, target_height_mm=tgt_mm, scale=sc, center_xy=center)
            self._prep_info = info
            sx, sy, sz = info.size_um
            self.model_banner.set(
                "ok",
                A.esc(
                    f"{info.source_name}: {sx:,.1f} × {sy:,.1f} × {sz:,.1f} µm "
                    f"(height {info.height_um:g} µm)"
                ),
            )
        except Exception as exc:
            self._prep_info = None
            self.model_banner.set("fail", A.esc(str(exc)))
        self._update_height_preview()
        self._update_cli_command()

    # ------------------------------------------------------------------ By-Height segment editor
    def _seed_default_segments(self) -> None:
        p1 = self._default_preset
        p2 = next((p["id"] for p in self._presets if p["id"] != p1), p1)
        self.set_segments_text(f"{p1}:10,{p2}:top")

    def set_segments_text(self, text: str) -> None:
        self.segments_edit.setText(text)
        self._sync_table_from_text(text)
        self._update_height_preview()
        self._update_cli_command()

    def _on_segments_text_edited(self, text: str) -> None:
        if self._syncing_segments:
            return
        self.assignmentChanged.emit()
        self._sync_table_from_text(text)
        self._update_height_preview()
        self._update_cli_command()

    def _sync_table_from_text(self, text: str) -> None:
        tokens = [tok.strip() for tok in str(text).split(",") if tok.strip()]
        rows: list[tuple[str, str]] = []
        for tok in tokens:
            if ":" in tok:
                prof, amt = tok.rsplit(":", 1)
                rows.append((prof.strip(), amt.strip()))
        if not rows and tokens:
            return
        self._syncing_segments = True
        try:
            self.segments_table.setRowCount(0)
            for prof, amt in rows:
                self._append_segment_row_widgets(prof, amt)
        finally:
            self._syncing_segments = False

    def _add_segment_row(self) -> None:
        self._default_preset = MM_SVC.default_preset_ref(self._main_preset())     # the window's preset now
        self._append_segment_row_widgets(self._default_preset, "top")
        self._sync_text_from_table()
        self.assignmentChanged.emit()                     # 1.9: a row added is a change of the assignment too

    def _append_segment_row_widgets(self, profile_ref: str, amount_text: str) -> None:
        r = self.segments_table.rowCount()
        self.segments_table.insertRow(r)

        idx_item = QTableWidgetItem(f"S{r + 1}")
        idx_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.segments_table.setItem(r, 0, idx_item)

        prof_combo = QComboBox(self.segments_table)
        prof_combo.setEditable(True)
        self._add_preset_items(prof_combo)
        if profile_ref:
            idx = prof_combo.findText(profile_ref)
            if idx >= 0:
                prof_combo.setCurrentIndex(idx)
            else:
                prof_combo.setCurrentText(profile_ref)
        prof_combo.currentTextChanged.connect(lambda _t: self._on_table_row_changed())
        self.segments_table.setCellWidget(r, 1, prof_combo)

        amt_edit = QLineEdit(amount_text, self.segments_table)
        amt_edit.setPlaceholderText("layers, 40um, or top")
        amt_edit.textChanged.connect(lambda _t: self._on_table_row_changed())
        self.segments_table.setCellWidget(r, 2, amt_edit)

        rm_btn = IconButton("x", "Remove segment", size=14, parent=self.segments_table)
        rm_btn.clicked.connect(lambda _=False, btn=rm_btn: self._remove_segment_by_btn(btn))
        self.segments_table.setCellWidget(r, 3, rm_btn)

    def _remove_segment_by_btn(self, btn: QWidget) -> None:
        for r in range(self.segments_table.rowCount()):
            if self.segments_table.cellWidget(r, 3) is btn:
                self.segments_table.removeRow(r)
                break
        for r in range(self.segments_table.rowCount()):
            it = self.segments_table.item(r, 0)
            if it is not None:
                it.setText(f"S{r + 1}")
        self._sync_text_from_table()
        self.assignmentChanged.emit()                     # 1.9: a row removed is a change of the assignment too

    def _on_table_row_changed(self) -> None:
        if self._syncing_segments:
            return
        self.assignmentChanged.emit()
        self._sync_text_from_table()

    def _sync_text_from_table(self) -> None:
        pairs: list[tuple[str, str]] = []
        for r in range(self.segments_table.rowCount()):
            cb = self.segments_table.cellWidget(r, 1)
            le = self.segments_table.cellWidget(r, 2)
            prof = cb.currentText().strip() if isinstance(cb, QComboBox) else ""
            amt = le.text().strip() if isinstance(le, QLineEdit) else ""
            if prof or amt:
                pairs.append((prof, amt))
        txt = MM_SVC.format_segments_text(pairs)
        self._syncing_segments = True
        try:
            self.segments_edit.setText(txt)
        finally:
            self._syncing_segments = False
        self._update_height_preview()
        self._update_cli_command()

    def _update_height_preview(self) -> None:
        seg_text = self.segments_edit.text().strip()
        if self._prep_info is None:
            self.height_preview_model.set_rows([])
            self.height_notes_lbl.hide()
            if self.stl_edit.text().strip():
                self.height_status_banner.set("info", "Inspect the STL to validate segments against model height.")
            else:
                self.height_status_banner.set("info", "Load an STL to preview layer bands.")
            return

        part_name = self.name_edit.text().strip() or self._prep_info.derived_name
        prev = MM_SVC.plan_height_preview(seg_text, self._prep_info.height_um, name=part_name,
                                          values=self._window_values())
        if not prev.valid:
            self.height_preview_model.set_rows([])
            self.height_notes_lbl.hide()
            self.height_status_banner.set("fail", A.esc(prev.error or "Invalid segments"))
            return

        rows = []
        for s in prev.segments:
            rows.append({
                "segment": s.label,
                "profile": s.spec.profile_ref,
                "n_layers": s.n_layers,
                "layer_height_um": s.layer_height_um,
                "z_start_um": s.z_start_um,
                "z_end_um": s.z_end_um,
                "k_range": f"{s.k_start}–{s.k_start + s.n_layers - 1}",
            })
        self.height_preview_model.set_rows(rows)
        self.height_status_banner.set(
            "ok",
            A.esc(
                f"{len(prev.segments)} segment(s) · {prev.total_layers} layers · "
                f"{prev.total_height_um:g} µm printed of {prev.model_height_um:g} µm"
            ),
        )
        notes = [A.ui_marks(n) for n in prev.notes]
        if notes:
            full_notes = "\n".join(notes)
            self.height_notes_lbl.setText(full_notes)
            self.height_notes_lbl.setToolTip(full_notes)
            self.height_notes_lbl.show()
        else:
            self.height_notes_lbl.hide()

    # ------------------------------------------------------------------ By-Body inspector & editor
    def inspect_bodies(self) -> None:
        raw = self.stl_edit.text().strip()
        if not raw:
            self.body_status_banner.set("warn", "Select an STL file first.")
            return
        tgt_mm, sc, center, err = self._transform_args()
        if err:
            self.body_status_banner.set("fail", A.esc(err))
            return
        p = Path(raw)
        if not p.is_file():
            self.body_status_banner.set("fail", A.esc(f"STL file not found: {p}"))
            return
        try:
            insp = MM_SVC.inspect_bodies(p, target_height_mm=tgt_mm, scale=sc, center_xy=center)
        except Exception as exc:
            self._bodies_info = None
            self.bodies_table.setRowCount(0)
            self.body_status_banner.set("fail", A.esc(str(exc)))
            self.model_banner.set("fail", A.esc(str(exc)))
            return

        self._bodies_info = insp
        if not self.name_edit.text().strip():
            self.name_edit.setText(insp.derived_name)

        offered = [b for b in insp.bodies if not b.empty]
        empty = [b.number for b in insp.bodies if b.empty]
        self.model_banner.set("ok", A.esc(f"{insp.source_name}: {len(offered)} body(ies) detected"))
        if empty:
            n = len(empty)
            self.left_out_lbl.setText(f"{n} empty shell{'s' if n != 1 else ''} left out (no volume): "
                                      f"{'they print' if n != 1 else 'it prints'} nothing and take{'' if n != 1 else 's'} "
                                      "no ink.")
            line = MM_SVC.MB.empty_shells_line(empty)
            self.left_out_lbl.setToolTip(line[:1].upper() + line[1:] + ".")
            self.left_out_lbl.show()
        else:
            self.left_out_lbl.hide()
        self._populate_bodies_table(offered)
        self._apply_map_to_bodies(insp)
        self._update_body_validation()
        self._update_cli_command()

    # ------------------------------------------------------------------ 1.9 (C4): the window's material map
    def _material_map(self) -> Any:
        """The window's material map (`material_map.MaterialMap`), None without a window that keeps one."""
        return getattr(self._app, "material_map", None)

    def _apply_map_to_bodies(self, insp: Any) -> bool:
        """The bodies' inks and the default ink from the material map, when it gives any and was made for these
        bodies (the same numbers and face counts); the body's label goes on its number.  True when applied."""
        mm = self._material_map()
        self.map_lbl.hide()
        if mm is None or not mm.has_body_inks() or self._source is None or not self.reading_window_model() \
                and not self.reading_design():
            return False
        why = mm.check_bodies(insp.bodies)
        if why:
            self.map_lbl.setText(why + ".")
            self.map_lbl.show()
            return False
        inks = mm.body_inks()
        self._syncing_bodies = True
        try:
            for r in range(self.bodies_table.rowCount()):
                it = self.bodies_table.item(r, 0)
                cb = self.bodies_table.cellWidget(r, 5)
                if it is None or not isinstance(cb, QComboBox):
                    continue
                n = int(it.text())
                it.setToolTip(mm.label_of(n))
                ink = inks.get(n)
                if ink:
                    i = cb.findText(ink)
                    cb.setCurrentIndex(i) if i >= 0 else cb.setCurrentText(ink)
                else:
                    cb.setCurrentIndex(0)                     # (Use default)
            d = mm.default_ink
            i = self.default_profile_combo.findText(d) if d else 0
            if d and i < 0:
                self.default_profile_combo.setCurrentText(d)
            else:
                self.default_profile_combo.setCurrentIndex(max(0, i))
        finally:
            self._syncing_bodies = False
        ng = len([g for g in mm.groups if g.ink and g.bodies])
        self.map_lbl.setText(f"Inks from the material map: {ng} group{'' if ng == 1 else 's'}"
                             + (f", default ink {mm.default_ink}" if mm.default_ink else ", no default ink") + ".")
        self.map_lbl.setToolTip("Set in the Materials panel beside the model view: click a body there, put it in a "
                                "group and give the group an ink. A change here is for this slice only.")
        self.map_lbl.show()
        return True

    # ------------------------------------------------------------------ 1.9: the sheet writes back into the map
    @contextmanager
    def quiet(self):
        """Changes made here by the window or the map (not by the user): not written back into the map."""
        self._wb_quiet += 1
        try:
            yield
        finally:
            self._wb_quiet -= 1

    def writing_back(self) -> bool:
        """The sheet is writing its assignment into the map now (the window does not write it back into the sheet)."""
        return bool(self._wb_writing)

    def _wb_schedule(self) -> None:
        if not self._wb_quiet:
            self._wb_timer.start()

    def _bands_from_text(self, text: str) -> Optional[list]:
        """The typed segments as the map's Z bands [(ink, top µm)] — a height in µm as typed, a number of layers × that
        ink's layer height (at the values every ink is sliced at), the tops summed from the plate up; None when the
        text does not parse or names an ink no preset gives."""
        try:
            specs = MM_SVC.MM.parse_segments(text)
        except Exception:
            return None
        values = self._window_values()
        out, z = [], 0.0
        for i, sp in enumerate(specs):
            if sp.to_top:
                if i != len(specs) - 1:
                    return None
                out.append((sp.profile_ref, None))
                break
            if sp.layers is not None:
                try:
                    prof, _entry = MM_SVC.MM.resolve_profile(sp.profile_ref, values)
                except Exception:
                    return None
                z += int(sp.layers) * float(prof.layer_height_um)
            else:
                z += float(sp.height_um)
            out.append((sp.profile_ref, z))
        return out or None

    def _map_edit(self, mm: Any) -> tuple[Optional[Callable[[Any], None]], str]:
        """(the edit that puts the sheet's assignment into the map `mm`, its words) — by height: the method and the
        segments as Z bands; by body: the method, each body's ink (a body changed here leaves its group for a group of
        its new ink, made when there is none; "(Use default)" takes it out of a group that gives it an ink) and the
        default ink, only when the map's bodies are the sheet's.  Moves stay the sheet's (the map keeps no move)."""
        if self.current_mode() == "height":
            text = self.segments_edit.text().strip()
            bands = None if text == mm.segments_text() else self._bands_from_text(text)

            def fn_h(m: Any) -> None:
                if bands is not None:
                    m.set_z_bands([(ink, top, next((b.colour for b in m.z_bands if b.ink == ink), ""))
                                   for ink, top in bands])
                m.set_method("height")
            return fn_h, ("the segments " + text) if bands is not None else "print by height"
        insp = self._bodies_info
        body_ok = insp is not None and bool(mm.bodies) and mm.check_bodies(insp.bodies) is None
        bmap, default_prof, _moves, err = self._collect_body_inputs()
        want: Optional[dict] = None
        if body_ok and not err:
            try:
                want = MM_SVC.MB.parse_body_map(bmap or "")
            except Exception:
                want = None

        def fn_b(m: Any) -> None:
            m.set_method("body")
            if want is None:
                return
            for n in m.offered():
                ink = want.get(n)
                g = m.group_of(n)
                if ink is None:
                    if g is not None and g.ink:
                        m.assign(n, None)
                    continue
                if g is not None and g.ink == ink:
                    continue
                target = next((x for x in m.groups if x.ink == ink), None)
                if target is None:
                    target = m.add_group(ink if m.group(ink) is None else None, ink)
                m.assign(n, target.name)
            m.set_default_ink(default_prof)
        return fn_b, "the body inks" if want is not None else "print by body"

    def write_back(self) -> bool:
        """The sheet's assignment into the window's material map as ONE undo step (`material_edit`), so the views, the
        Materials panel and the next sheet agree — only while the sheet reads the window's model or design.  True when
        the map changed."""
        self._wb_timer.stop()
        mm = self._material_map()
        edit = getattr(self._app, "material_edit", None)
        if mm is None or not callable(edit) or self._wb_quiet or self._wb_writing:
            return False
        if not (self.reading_window_model() or self.reading_design()):
            return False
        fn, what = self._map_edit(mm)
        if fn is None:
            return False
        work = mm.copy()
        try:
            fn(work)
        except Exception:
            return False                                 # an assignment the map cannot hold: the sheet keeps it
        if work == mm:
            return False
        self._wb_writing = True
        try:
            ok = bool(edit(f"Multi-material: {what}", fn))
        finally:
            self._wb_writing = False
        self._map_seen = mm.to_dict()
        return ok

    def close_sheet(self) -> None:
        if self._wb_timer.isActive():                    # an edit made just before closing is kept
            self.write_back()
        super().close_sheet()

    def apply_material_map(self) -> bool:
        """The material map's method, Z bands (as segments) and body inks, as the sheet's own inputs.  True when the
        map gave anything."""
        with self.quiet():
            return self._apply_material_map()

    def _apply_material_map(self) -> bool:
        mm = self._material_map()
        if mm is None or mm.is_empty() and not mm.default_ink:
            return False
        self._map_seen = mm.to_dict()
        did = False
        if mm.has_bands():
            self.set_segments_text(mm.segments_text())
            did = True
        # the map's method, else the one it holds inks for (body inks first: the panel edits them first)
        method = mm.method or ("body" if mm.has_body_inks() else "height" if mm.has_bands() else None)
        if method in ("body", "height") and method != self.current_mode():
            self.set_mode(method)
            did = True
        if self._bodies_info is not None and mm.has_body_inks():
            did = self._apply_map_to_bodies(self._bodies_info) or did
            self._update_body_validation()
            self._update_cli_command()
        return did

    def _populate_bodies_table(self, bodies: list[MM_SVC.BodyInfo]) -> None:
        self._syncing_bodies = True
        try:
            self.bodies_table.setRowCount(0)
            for idx, b in enumerate(bodies):
                self.bodies_table.insertRow(idx)

                it_num = QTableWidgetItem(str(b.number))
                it_num.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.bodies_table.setItem(idx, 0, it_num)

                closed_txt = "yes" if b.closed else "no"
                if b.shells > 1:
                    closed_txt += f" ({b.shells - 1} cav)"
                it_closed = QTableWidgetItem(closed_txt)
                it_closed.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.bodies_table.setItem(idx, 1, it_closed)

                sx, sy, sz = b.size_um
                it_sz = QTableWidgetItem(f"{sx:.4g} × {sy:.4g} × {sz:.4g}")
                it_sz.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.bodies_table.setItem(idx, 2, it_sz)

                it_z = QTableWidgetItem(f"{b.z_um[0]:.4g}–{b.z_um[1]:.4g}")
                it_z.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.bodies_table.setItem(idx, 3, it_z)

                vol_txt = "—" if b.volume_um3 is None else f"{b.volume_um3:.4g}"
                it_vol = QTableWidgetItem(vol_txt)
                it_vol.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.bodies_table.setItem(idx, 4, it_vol)

                cb = QComboBox(self.bodies_table)
                cb.setEditable(True)
                cb.addItem("(Use default)", "")
                self._add_preset_items(cb)
                if idx < len(self._presets):
                    cb.setCurrentIndex(idx + 1)
                elif self._presets:
                    cb.setCurrentIndex(1)
                cb.currentTextChanged.connect(lambda _t: self._on_body_controls_changed())
                self.bodies_table.setCellWidget(idx, 5, cb)

                mv_edit = QLineEdit(self.bodies_table)
                mv_edit.setPlaceholderText("0, 0, 0")
                mv_edit.setToolTip("Optional translation dx, dy[, dz] in µm")
                mv_edit.textChanged.connect(lambda _t: self._on_body_controls_changed())
                self.bodies_table.setCellWidget(idx, 6, mv_edit)
        finally:
            self._syncing_bodies = False

    def set_body_profile(self, body_number: int, profile_ref: str) -> None:
        for r in range(self.bodies_table.rowCount()):
            it = self.bodies_table.item(r, 0)
            if it is not None and it.text() == str(body_number):
                cb = self.bodies_table.cellWidget(r, 5)
                if isinstance(cb, QComboBox):
                    idx = cb.findText(profile_ref)
                    if idx >= 0:
                        cb.setCurrentIndex(idx)
                    else:
                        cb.setCurrentText(profile_ref)
                break

    def set_body_move(self, body_number: int, dx: float, dy: float, dz: Optional[float] = None) -> None:
        txt = f"{dx:g}, {dy:g}" if dz is None else f"{dx:g}, {dy:g}, {dz:g}"
        for r in range(self.bodies_table.rowCount()):
            it = self.bodies_table.item(r, 0)
            if it is not None and it.text() == str(body_number):
                le = self.bodies_table.cellWidget(r, 6)
                if isinstance(le, QLineEdit):
                    le.setText(txt)
                break

    def _collect_body_inputs(self) -> tuple[Optional[str], Optional[str], list[str], Optional[str]]:
        assignments: dict[int, str] = {}
        moves: list[str] = []
        for r in range(self.bodies_table.rowCount()):
            it = self.bodies_table.item(r, 0)
            if it is None:
                continue
            bnum = int(it.text())
            cb = self.bodies_table.cellWidget(r, 5)
            if isinstance(cb, QComboBox):
                val = cb.currentData() if cb.currentText() == "(Use default)" else cb.currentText().strip()
                if val and val != "(Use default)":
                    assignments[bnum] = val
            le = self.bodies_table.cellWidget(r, 6)
            if isinstance(le, QLineEdit):
                mtxt = le.text().strip()
                if mtxt:
                    if not _MOVE_RE.match(mtxt):
                        return None, None, [], f"Body {bnum} move {mtxt!r}: expected dx, dy[, dz] in µm"
                    moves.append(f"{bnum}:{mtxt.replace(' ', '')}")

        def_txt = self.default_profile_combo.currentText().strip()
        default_prof = None if def_txt in ("", "(None)") else def_txt
        bmap = MM_SVC.format_body_map(assignments) or None
        return bmap, default_prof, moves, None

    def _on_body_controls_changed(self) -> None:
        if self._syncing_bodies:
            return
        self.assignmentChanged.emit()
        self._update_body_validation()
        self._update_cli_command()

    def _update_body_validation(self) -> None:
        if self._bodies_info is None:
            return
        bmap, default_prof, moves, fmt_err = self._collect_body_inputs()
        if fmt_err:
            self.body_status_banner.set("fail", A.esc(fmt_err))
            return
        part_name = self.name_edit.text().strip() or self._bodies_info.derived_name
        refs, _mv, notes, err = MM_SVC.validate_body_plan(
            self._bodies_info.loaded[1],
            body_map_text=bmap,
            default_profile=default_prof,
            moves=moves,
            name=part_name,
            raise_on_error=False,
            values=self._window_values(),
        )
        if err:
            self.body_status_banner.set("fail", A.esc(A.ui_marks(MM_SVC.plain_flags(err))))
            return
        summary = ", ".join(f"B{k}:{v}" for k, v in sorted(refs.items()))
        empty = [b.number for b in self._bodies_info.bodies if b.empty]
        shown = [n for n in notes if not (empty and n == MM_SVC.MB.empty_shells_line(empty))]   # said above the table
        note_str = (" · " + "; ".join(A.ui_marks(MM_SVC.plain_flags(n)) for n in shown)) if shown else ""
        self.body_status_banner.set("ok", A.esc(f"Ready: {len(refs)} body(ies) assigned ({summary}){note_str}"))

    # ------------------------------------------------------------------ CLI command & execution
    def _cli_stl(self) -> str:
        """The STL the command line names: the design's file as Export writes it (`<design>.stl`), a model written
        from the window by its name (1.9, C1), else the path."""
        if self.reading_design() or (self.reading_window_model() and self._source["kind"] != "file"):
            return Path(self._source["path"]).name
        return self.stl_edit.text().strip() or "part.stl"

    def _update_cli_command(self) -> None:
        raw_stl = self._cli_stl()
        name = self.name_edit.text().strip() or None
        tgt_mm, sc, center, _err = self._transform_args()
        st = self._current_settings()
        values, sw = self._window_values(), self._switches()
        if self.current_mode() == "height":
            cmd = MM_SVC.build_multi_cli_command(
                "height",
                raw_stl,
                name=name,
                target_height_mm=tgt_mm,
                scale=sc,
                center_xy=center,
                segments=self.segments_edit.text().strip(),
                settings=st,
                values=values,
                **sw,
            )
        else:
            bmap, default_prof, moves, _ferr = self._collect_body_inputs()
            cmd = MM_SVC.build_multi_cli_command(
                "body",
                raw_stl,
                name=name,
                target_height_mm=tgt_mm,
                scale=sc,
                center_xy=center,
                bodies=bmap,
                default_profile=default_prof,
                moves=moves,
                settings=st,
                values=values,
                **sw,
            )
        self.cli_edit.setText(cmd)
        self._refresh_values()

    # ------------------------------------------------------------------ presets lacking a value
    def _used_refs(self) -> list[str]:
        """The presets the current inputs use (by height: the segments; by body: the bodies' assignments)."""
        try:
            if self.current_mode() == "height":
                return [sp.profile_ref for sp in MM_SVC.MM.parse_segments(self.segments_edit.text().strip())]
            if self._bodies_info is None:
                return []
            bmap, default_prof, moves, err = self._collect_body_inputs()
            if err:
                return []
            refs, _mv, _notes, perr = MM_SVC.validate_body_plan(
                self._bodies_info.loaded[1], body_map_text=bmap, default_profile=default_prof, moves=moves,
                name=self.name_edit.text().strip() or self._bodies_info.derived_name, raise_on_error=False,
                values=self._window_values())
            return [] if perr else list(refs.values())
        except Exception:
            return []

    def _accepted(self) -> tuple[str, ...]:
        return MM_SVC.ASSUMABLE if not self.assume_chk.isHidden() and self.assume_chk.isChecked() else ()

    def _refresh_values(self) -> None:
        """The one line of process values (the window's confirmed ones, else each ink's preset); then, for each value
        a used preset lacks and the window does not give, which number would be used and where it comes from; the tick
        box is the user's yes (cleared whenever the missing values change)."""
        if not hasattr(self, "assume_chk"):
            return                                       # still being built
        values = self._window_values()
        line, tip = self._values_line(values)
        self.process_lbl.setText(line)
        self.process_lbl.setToolTip(tip)
        gaps = MM_SVC.check_preset_values(self._used_refs(), values)
        key = tuple((g.ref, g.field, g.assumed) for g in gaps)
        if key != self._gap_key:
            self._gap_key = key
            self.assume_chk.setChecked(False)
        if not gaps:
            self.values_banner.hide()
            self.assume_chk.hide()
            return
        lines, ok = [], [g for g in gaps if g.assumed is not None]
        for g in gaps:
            if g.assumed is None:
                lines.append(MM_SVC.preset_gap_message([g]) or "")
                continue
            unit = "°" if g.field == "critical_angle_deg" else " µm"
            line = (f"Preset {g.ref} has no {g.words} in the preset table: {g.assumed:g}{unit} is used, assumed "
                    f"(the value the command line uses). Confirm a {g.words} in Settings to slice every ink at yours.")
            lines.append(line)
        refused = any(g.assumed is None for g in gaps)
        self.values_banner.set("fail" if refused else "warn", A.esc(" ".join(lines)))
        self.values_banner.show()
        if ok and not refused:
            first = ok[0]
            refs = ", ".join(dict.fromkeys(g.ref for g in ok))
            self.assume_chk.setText(f"{first.accept_text()} (preset {refs})")
            self.assume_chk.show()
        else:
            self.assume_chk.hide()

    def _preset_refusal(self, refs: list[str], values: Optional[dict] = None) -> Optional[str]:
        return MM_SVC.preset_gap_message(MM_SVC.check_preset_values(refs, values), self._accepted())

    def _copy_cli_command(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.cli_edit.text())
        self._toast("info", "CLI command copied.")

    def _set_busy(self, busy: bool) -> None:
        self._running = busy
        self.run_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_lbl.setText("Slicing…")
        else:
            self.progress_bar.setRange(0, 100)

    def start_slice(self) -> None:
        if self._running:
            return
        raw = self.stl_edit.text().strip()
        if not raw or not Path(raw).is_file():
            self.run_banner.set("fail", "Select an existing STL file before slicing.")
            self.run_banner.show()
            return
        tgt_mm, sc, center, err = self._transform_args()
        if err:
            self.run_banner.set("fail", A.esc(err))
            self.run_banner.show()
            return
        zsep = self.zsep_refusal()                       # 1.9: never a uniform slice of a shape scaled apart in Z
        if zsep:
            self.optimize_btn.hide()
            self.run_banner.set("fail", A.esc(zsep))
            self.run_banner.show()
            return
        self.write_back()                                # 1.9: what is sliced (and then shown) is the map's

        stl_path = Path(raw)
        name = self.name_edit.text().strip() or None
        st = self._current_settings()
        mode = self.current_mode()
        values = self._window_values()                   # the window's confirmed values, as the job starts
        sw = self._switches()

        self._refresh_values()
        accepted = self._accepted()
        if mode == "height":
            seg_text = self.segments_edit.text().strip()
            refusal = self._preset_refusal(self._used_refs(), values)
            if refusal:
                self.run_banner.set("fail", A.esc(refusal))
                self.run_banner.show()
                return

            def work(cancel_token=None):
                return MM_SVC.slice_by_height(
                    stl_path,
                    seg_text,
                    name=name,
                    target_height_mm=tgt_mm,
                    scale=sc,
                    center_xy=center,
                    settings=st,
                    workers=1,
                    progress=lambda ev: self._progress_sig.emit(ev),
                    cancel_token=cancel_token,
                    accept_assumed=accepted,
                    values=values,
                    **sw,
                )

        else:
            if self._bodies_info is None:
                self.inspect_bodies()
            bmap, default_prof, moves, fmt_err = self._collect_body_inputs()
            if fmt_err:
                self.run_banner.set("fail", A.esc(fmt_err))
                self.run_banner.show()
                return
            if self._bodies_info is not None:
                _r, _m, _n, plan_err = MM_SVC.validate_body_plan(
                    self._bodies_info.loaded[1], body_map_text=bmap, default_profile=default_prof, moves=moves,
                    name=name or self._bodies_info.derived_name, raise_on_error=False, values=values)
                if plan_err:
                    self._show_run_refusal(plan_err)
                    return
            self._refresh_values()
            accepted = self._accepted()
            refusal = self._preset_refusal(self._used_refs(), values)
            if refusal:
                self.run_banner.set("fail", A.esc(refusal))
                self.run_banner.show()
                return

            def work(cancel_token=None):
                return MM_SVC.slice_by_body(
                    stl_path,
                    bmap,
                    default_prof,
                    moves,
                    name=name,
                    target_height_mm=tgt_mm,
                    scale=sc,
                    center_xy=center,
                    settings=st,
                    workers=1,
                    progress=lambda ev: self._progress_sig.emit(ev),
                    cancel_token=cancel_token,
                    accept_assumed=accepted,
                    values=values,
                    **sw,
                )

        self.run_banner.hide()
        self.optimize_btn.hide()
        self._set_busy(True)
        self._bg.submit_job("multimat", work, on_done=self._on_slice_done, on_error=self._on_slice_error)

    def cancel_slice(self) -> None:
        if self._running:
            self._bg.cancel("multimat")
            self._set_busy(False)
            self.progress_bar.setValue(0)
            self.progress_lbl.setText("Cancelled")
            self.run_banner.set("warn", "Multi-material slice cancelled.")
            self.run_banner.show()

    def _on_progress_event(self, ev: Any) -> None:
        if not self._running:
            return
        frac = getattr(ev, "fraction", None)
        if frac is not None:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(max(0, min(100, int(round(float(frac) * 100)))))
        msg = str(getattr(ev, "message", "") or getattr(ev, "stage", "") or "Slicing…")
        self.progress_lbl.setText(A.ui_marks(msg))

    def _on_slice_done(self, outcome: MM_SVC.HeightSliceOutcome | MM_SVC.BodySliceOutcome) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(100)
        self.progress_lbl.setText("Done")
        self._outcome = outcome
        self._render_outcome(outcome)
        self.sliceFinished.emit(outcome)

    def _on_slice_error(self, exc: BaseException) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(0)
        if isinstance(exc, (JobCancelled, Cancelled)):
            self.progress_lbl.setText("Cancelled")
            self.run_banner.set("warn", "Multi-material slice cancelled.")
            why = "the slice was cancelled"
        else:
            self.progress_lbl.setText("Failed")
            why = A.ui_marks(MM_SVC.plain_flags(str(exc)))
            self.run_banner.set("fail", A.esc(why))
        self.run_banner.show()
        self.sliceFailed.emit(why)

    # ------------------------------------------------------------------ 1.9 (C2 / C3): runs for the main window
    def sync_from_window(self) -> None:
        """Read what the window holds now when it changed since the sheet last read it (as opening the sheet does)."""
        key = self._window_key()
        if key is not None and key != self._app_key:
            self._refresh_from_app(only_if_empty=False)

    def running(self) -> bool:
        return bool(self._running)

    def refusal_text(self) -> str:
        """The run banner's words (plain), "" when it is hidden."""
        import html as _html
        if self.run_banner.isHidden():
            return ""
        return _html.unescape(re.sub(r"<[^>]+>", "", self.run_banner._text.text())).strip()

    def _auto_start(self) -> Optional[str]:
        self._auto_run = False
        self.start_slice()
        if self._running:
            return None
        return self.refusal_text() or "the multi-material tool could not start the slice"

    def request_run(self, segments_text: Optional[str] = None) -> Optional[str]:
        """Slice for the main window, in the background with a cancel token, as Slice here does: by height with
        `segments_text` (a Z split made on the layer slider — the typed tool then shows the same bands), or with the
        sheet's own assignment (None).  None when it started (or starts once the window's design is read), else why it
        cannot start."""
        if segments_text is not None:
            self.set_mode("height")
            self.set_segments_text(segments_text)
        self.sync_from_window()
        if self._pending_dirs:                            # the window's design is being read: it starts once it is
            self._auto_run = True
            return None
        return self._auto_start()

    # ------------------------------------------------------------------ results & exports
    def _set_results_empty(self) -> None:
        clear_layout(self.checks_lay)
        self.checks_lay.addWidget(label("No slice results yet.", "muted"))
        self.files_model.set_rows([])
        self.runsheet_edit.clear()

    def _render_outcome(self, outcome: MM_SVC.HeightSliceOutcome | MM_SVC.BodySliceOutcome) -> None:
        clear_layout(self.checks_lay)
        for b in outcome.badges:
            row = QHBoxLayout()
            row.setSpacing(SP["xs"])
            chip = StatusChip(b.severity, _badge_word(b.severity), word=False, parent=self.checks_host)
            detail_clean = A.ui_marks(MM_SVC.plain_flags(b.detail))
            title_clean = A.ui_marks(MM_SVC.plain_flags(b.title))
            budget = max(20, 96 - len(title_clean) - 3)
            shown_detail = detail_clean if len(detail_clean) <= budget else (detail_clean[: budget - 1].rstrip() + "…")
            line = StatusLine(b.severity, f"<b>{A.esc(title_clean)}</b> — {A.esc(shown_detail)}", small=True)
            line.setToolTip(f"{title_clean} — {detail_clean}")
            row.addWidget(chip, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(line, 1)
            self.checks_lay.addLayout(row)

        frows = [
            {"name": gf.name, "kind": gf.kind, "size_text": _fmt_size(gf.size_bytes)}
            for gf in outcome.files
        ]
        self.files_model.set_rows(frows)
        self.runsheet_edit.setPlainText(A.ui_marks(MM_SVC.plain_flags(outcome.run_sheet_md)))
        cmd = outcome.cli_command
        if self.reading_design() and Path(outcome.stl_path) == Path(self._source["path"]):
            cmd = cmd.replace(str(outcome.stl_path), Path(outcome.stl_path).name, 1)
        self.cli_edit.setText(cmd)
        self.export_folder_btn.setEnabled(True)
        self.export_zip_btn.setEnabled(True)
        self.optimize_btn.hide()
        if outcome.fails:
            text = f"Completed with {outcome.fails} failure(s) and {outcome.warns} warning(s)."
            why = MM_SVC.failure_reason(outcome)
            if why:
                text += " " + A.ui_marks(why)
            if not self.reading_design() and self._window_design() is None and self._can_optimize():
                text += (" This is the file as opened: Optimize for AJ redesigns it so that it prints; then give inks "
                         "to the parts of that design.")
                self.optimize_btn.show()
            self.run_banner.set("warn", A.esc(text))
        elif outcome.warns:
            self.run_banner.set("warn", f"Completed with {outcome.warns} warning(s).")
        else:
            self.run_banner.set("ok", f"Completed cleanly: {len(outcome.files)} file(s) ready to export.")
        self.run_banner.show()

    def export_folder(self, folder_path: Optional[str | Path] = None) -> Optional[Path]:
        if self._outcome is None:
            return None
        files = MM_SVC.build_multimat_files(self._outcome)
        save_folder = getattr(self._app, "save_folder", None)
        if folder_path is None and callable(save_folder):
            return save_folder(files, self._outcome.name)
        if folder_path is None:
            dialogs = getattr(self._app, "dialogs", None)
            if dialogs is not None and callable(getattr(dialogs, "folder", None)):
                picked = dialogs.folder(f"Folder for {self._outcome.name}", str(Path.home()))
            else:
                picked = QFileDialog.getExistingDirectory(self, f"Folder for {self._outcome.name}", str(Path.home()))
            if not picked:
                return None
            folder_path = picked
        written = MM_SVC.export_multimat_folder(self._outcome, Path(folder_path))
        self._toast("ok", f"Saved {len(written)} file(s) to {folder_path}")
        return Path(folder_path)

    def export_zip(self, zip_path: Optional[str | Path] = None) -> Optional[Path]:
        if self._outcome is None:
            return None
        raw = MM_SVC.write_multimat_zip(self._outcome)
        default_name = f"{self._outcome.name}_multimat.zip"
        save_bytes = getattr(self._app, "save_bytes", None)
        if zip_path is None and callable(save_bytes):
            return save_bytes(raw, default_name, "ZIP archive (*.zip)")
        if zip_path is None:
            dialogs = getattr(self._app, "dialogs", None)
            if dialogs is not None and callable(getattr(dialogs, "save_path", None)):
                picked = dialogs.save_path(f"Save {default_name}", str(Path.home() / default_name), "ZIP archive (*.zip)")
            else:
                picked, _ = QFileDialog.getSaveFileName(
                    self,
                    f"Save {default_name}",
                    str(Path.home() / default_name),
                    "ZIP archive (*.zip)",
                )
            if not picked:
                return None
            zip_path = picked
        zp = Path(zip_path)
        zp.parent.mkdir(parents=True, exist_ok=True)
        zp.write_bytes(raw)
        self._toast("ok", f"Saved {zp.name}")
        return zp

    def _show_run_refusal(self, msg: str) -> None:
        self.optimize_btn.hide()
        self.run_banner.set("fail", A.esc(A.ui_marks(MM_SVC.plain_flags(msg))))
        self.run_banner.show()

    def _can_optimize(self) -> bool:
        return callable(getattr(self._app, "open_optimizer", None))

    def _optimize_first(self) -> None:
        """The failed run's *Optimize for AJ…*: close the sheet and open the optimizer on the window's model."""
        fn = getattr(self._app, "open_optimizer", None)
        self.close_sheet()
        if callable(fn):
            fn()

    def _open_help_topic(self) -> None:
        self.close_sheet()
        if callable(self._open_guide):
            self._open_guide()

    def _toast(self, sev: str, msg: str) -> None:
        fn = getattr(self._app, "toast", None)
        if callable(fn):
            fn(sev, msg)

    def wait_idle(self, timeout_s: float = 60.0) -> bool:
        """Wait for background jobs to finish (used in headless tests)."""
        fn = getattr(self._bg, "wait_idle", None)
        return bool(fn(timeout_s)) if callable(fn) else True

    def retheme(self, theme: str) -> None:
        super().retheme(theme)
        for child in self.findChildren(QWidget):
            if child is not self and hasattr(child, "retheme") and callable(child.retheme):
                try:
                    child.retheme(theme)
                except Exception:
                    pass

    def closeEvent(self, ev) -> None:
        sig, self._settings_sig = getattr(self, "_settings_sig", None), None
        if sig is not None:
            try:
                sig.disconnect(self._on_window_settings_changed)
            except (RuntimeError, TypeError):
                pass
        if callable(getattr(self._bg, "supersede", None)):
            self._bg.supersede("multimat_design")            # a preparation still running is dropped
        self._drop_design_dir(pending=True)
        if self._own_bg is not None:
            self._own_bg.shutdown()
            self._own_bg = None
        super().closeEvent(ev)


__all__ = ["MultiMaterialSheet"]
