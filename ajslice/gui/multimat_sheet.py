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

from PySide6.QtCore import Qt, Signal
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

        self._progress_sig.connect(self._on_progress_event)

        self._build_ui()
        self._seed_default_segments()
        self._refresh_from_app(only_if_empty=True)
        self._update_cli_command()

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
            tooltip="Read the window's model: its optimized design when there is one, else the file as opened",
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
        self.height_field.valueEdited.connect(lambda _v: self._on_model_inputs_changed())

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
        self.scale_field.valueEdited.connect(lambda _v: self._on_model_inputs_changed())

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

        # rule U-1 (FOLLOWUPS K5): the command line is not shown in the sheet; Copy CLI puts it on the clipboard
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
        self.segments_edit.setPlaceholderText("e.g. 300-LFP:10,300-NMC:top")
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
                st = settings_panel.state()
                return MM_SVC.default_slice_settings(
                    fill=str(getattr(st, "fill", "auto") or "auto"),
                    passes=int(getattr(st, "passes", 1) or 1),
                    cal_box=bool(getattr(st, "cal_box", False)),
                    keep_fillets=bool(getattr(st, "keep_fillets", False)),
                    thin=str(getattr(st, "thin", "widen") or "widen"),
                    growth=str(getattr(st, "growth", "auto") or "auto"),
                    order=str(getattr(st, "order", "nearest") or "nearest"),
                    edge=str(getattr(st, "edge", "auto") or "auto"),
                )
            except Exception:
                pass
        return MM_SVC.default_slice_settings()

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
        path = getattr(getattr(self._app, "model", None), "path", None)
        return ("file", str(path)) if path else None

    def open_sheet(self) -> None:
        """Opening the sheet reads what the window holds now when that changed since the sheet last read it (an
        optimized design made after the sheet was first opened replaces the file)."""
        key = self._window_key()
        if key is not None and key != self._app_key:
            self._refresh_from_app(only_if_empty=False)
        super().open_sheet()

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
        else:
            self.source_lbl.setText("Reading the original file as opened (the window holds no optimized design).")
        self.source_lbl.show()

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

    def reading_design(self) -> bool:
        """The sheet reads the window's optimized design now."""
        src = self._source
        return bool(src and src["kind"] == "design" and str(src["path"]) == self.stl_edit.text().strip())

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
        self.stl_edit.setText(str(path))
        if not self.name_edit.text().strip():
            try:
                self.name_edit.setText(MM_SVC.derived_name(path))
            except Exception:
                pass
        model_card = getattr(self._app, "model_card", None)
        settings_panel = getattr(self._app, "settings", None)
        if model_card is not None and callable(getattr(model_card, "size_choice", None)):
            try:
                prof = getattr(settings_panel.state(), "prof", None) if settings_panel is not None else None
                if prof is not None:
                    sc = model_card.size_choice(prof)
                    if getattr(sc, "height_mm", None) and not getattr(sc, "scale", None):
                        self.height_field.setValue(float(sc.height_mm) * 1000.0)
                        self.scale_field.setValue(None)
                    elif getattr(sc, "scale", None) and abs(float(sc.scale) - 1.0) > 1e-9:
                        self.scale_field.setValue(float(sc.scale))
                        self.height_field.setValue(None)
            except Exception:
                pass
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

    def _on_table_row_changed(self) -> None:
        if self._syncing_segments:
            return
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
        prev = MM_SVC.plan_height_preview(seg_text, self._prep_info.height_um, name=part_name)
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
        self._update_body_validation()
        self._update_cli_command()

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
        """The STL the command line names: the design's file as Export writes it (`<design>.stl`), else the path."""
        if self.reading_design():
            return Path(self._source["path"]).name
        return self.stl_edit.text().strip() or "part.stl"

    def _update_cli_command(self) -> None:
        raw_stl = self._cli_stl()
        name = self.name_edit.text().strip() or None
        tgt_mm, sc, center, _err = self._transform_args()
        st = self._current_settings()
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
                name=self.name_edit.text().strip() or self._bodies_info.derived_name, raise_on_error=False)
            return [] if perr else list(refs.values())
        except Exception:
            return []

    def _window_value(self, ref: str, field: str) -> Optional[float]:
        """The main window's value of `field` when it has preset `ref` selected and its values confirmed."""
        settings_panel = getattr(self._app, "settings", None)
        if settings_panel is None or not callable(getattr(settings_panel, "state", None)):
            return None
        try:
            st = settings_panel.state()
            if not getattr(st, "confirmed", False) or str(getattr(st, "nozzle", "")) != str(ref) or st.prof is None:
                return None
            return float(getattr(st.prof, field))
        except Exception:
            return None

    def _accepted(self) -> tuple[str, ...]:
        return MM_SVC.ASSUMABLE if not self.assume_chk.isHidden() and self.assume_chk.isChecked() else ()

    def _refresh_values(self) -> None:
        """Say, for each value a used preset lacks, which number would be used and where it comes from; the tick box
        is the user's yes (cleared whenever the missing values change)."""
        if not hasattr(self, "assume_chk"):
            return                                       # still being built
        gaps = MM_SVC.check_preset_values(self._used_refs())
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
                    "(the value the command line uses).")
            mine = self._window_value(g.ref, g.field)
            if mine is not None:
                line += (f" Your confirmed {mine:g}{unit} (yours, from the main window) is not used here: the command "
                         f"line cannot be given a {g.words}, and these files match its files.")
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

    def _preset_refusal(self, refs: list[str]) -> Optional[str]:
        return MM_SVC.preset_gap_message(MM_SVC.check_preset_values(refs), self._accepted())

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

        stl_path = Path(raw)
        name = self.name_edit.text().strip() or None
        st = self._current_settings()
        mode = self.current_mode()

        self._refresh_values()
        accepted = self._accepted()
        if mode == "height":
            seg_text = self.segments_edit.text().strip()
            refusal = self._preset_refusal(self._used_refs())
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
                    name=name or self._bodies_info.derived_name, raise_on_error=False)
                if plan_err:
                    self._show_run_refusal(plan_err)
                    return
            self._refresh_values()
            accepted = self._accepted()
            refusal = self._preset_refusal(self._used_refs())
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
        else:
            self.progress_lbl.setText("Failed")
            self.run_banner.set("fail", A.esc(A.ui_marks(MM_SVC.plain_flags(str(exc)))))
        self.run_banner.show()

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
        if callable(getattr(self._bg, "supersede", None)):
            self._bg.supersede("multimat_design")            # a preparation still running is dropped
        self._drop_design_dir(pending=True)
        if self._own_bg is not None:
            self._own_bg.shutdown()
            self._own_bg = None
        super().closeEvent(ev)


__all__ = ["MultiMaterialSheet"]
