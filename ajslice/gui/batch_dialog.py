"""
ajslice.gui.batch_dialog — v1.1 F: *Batch…* — slice or optimize several STLs with the ACTIVE profile
(the header preset and your values) and one size, each file in its own process (`ajslice.batch.run_batch` on a
worker thread), with a progress row per file, Cancel, and the summary (batch_summary.html) opened when done.
Nothing is written per file unless "Keep each file's outputs" is ticked; the input folders are never written to.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QGridLayout, QHBoxLayout, QHeaderView, QLineEdit,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import batch as B
from .sheets import Sheet
from .widgets import Button, NumberField, SegmentedControl, TagLabel, label, overline

# v1.6: the file dialog does not offer 3MF (no reader is shipped for it)
MESH_FILTER = "Meshes (" + " ".join(f"*{s}" for s in B.MESH_SUFFIXES if s != ".3mf") + ");;All files (*)"
#: about 500 µm tall and at most 8 mm wide (user-editable)
DEFAULT_MAX_HEIGHT_UM = 500.0
DEFAULT_MAX_WIDTH_UM = 8000.0
STATUS_TEXT = {"pending": "waiting", "running": "running", "done": "done", "error": "error", "timeout": "timed out",
               "crashed": "crashed", "cancelled": "cancelled", "skipped": "skipped"}


def profile_flags(prof) -> dict:
    """The active ProcessProfile → the batch's profile flags (dest → value): the preset, and every value YOU typed
    (`user_supplied`) — the same profile the slice and the optimizer use in the app."""
    out = {"nozzle": prof.nozzle_um}
    sup = set(prof.user_supplied or ())
    for dest, f in B.PROFILE_FIELDS.items():
        if f in sup and getattr(prof, f, None) is not None:
            out[dest] = getattr(prof, f)
    return out


class _Bridge(QObject):
    event = Signal(dict)
    finished = Signal(object, str)


class BatchSheet(Sheet):
    """File › Batch…"""

    def __init__(self, host: QWidget, *, profile: Callable[[], Any], pick_files: Callable[[], list],
                 pick_folder: Callable[[str], Optional[str]], open_url: Optional[Callable[[str], None]] = None,
                 toast: Optional[Callable[..., Any]] = None, confirmed: Optional[Callable[[], bool]] = None) -> None:
        super().__init__(host, "Batch", width=980, tall=True,
                         subtitle="Slice or optimize several models with the active profile and one size.")
        self.subtitle.setToolTip("Each file runs in its own process, one at a time; a file that fails is reported and "
                                 "the batch goes on. Nothing is written per file unless you keep the outputs.")
        self._profile = profile
        self._pick_files = pick_files
        self._pick_folder = pick_folder
        self._open_url = open_url or (lambda u: QDesktopServices.openUrl(QUrl.fromLocalFile(u)))
        self._toast = toast
        self._confirmed = confirmed or (lambda: True)
        self._inputs: list[str] = []
        self._thread: Optional[threading.Thread] = None
        self._cancel: Optional[threading.Event] = None
        self.report = None
        self.bridge = _Bridge(self)
        self.bridge.event.connect(self._on_event)
        self.bridge.finished.connect(self._on_finished)
        self._items: dict[str, QTreeWidgetItem] = {}

        # ---- inputs
        self.body.addWidget(overline("Models"))
        row = QHBoxLayout()
        self.add_files_btn = Button("Add files…", "secondary", icon_name="file-up")
        self.add_files_btn.clicked.connect(self.add_files)
        self.add_folder_btn = Button("Add folder…", "secondary", icon_name="folder-open",
                                     tooltip="Every mesh file in the folder (not its sub-folders)")
        self.add_folder_btn.clicked.connect(self.add_folder)
        self.clear_btn = Button("Clear", "ghost")
        self.clear_btn.clicked.connect(self.clear_inputs)
        for b in (self.add_files_btn, self.add_folder_btn, self.clear_btn):
            row.addWidget(b)
        row.addStretch(1)
        self.count_lbl = label("No models yet", "caption")
        row.addWidget(self.count_lbl)
        self.body.addLayout(row)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["File", "Status", "Result"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tree.setMinimumHeight(200)
        h = self.tree.header()
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        h.resizeSection(0, 300)
        self.body.addWidget(self.tree, 1)

        # ---- what to run
        self.body.addWidget(overline("Run"))
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(8)
        g.addWidget(label("Mode", "label"), 0, 0)
        self.mode = SegmentedControl([("slice", "Slice"), ("optimize", "Optimize")], current="slice")
        self.mode.changed.connect(lambda _k: self._sync())
        g.addWidget(self.mode, 0, 1)
        self.intent_lbl = label("Intent", "label")
        g.addWidget(self.intent_lbl, 0, 2)
        try:
            from ..optimize.contracts import INTENT_LABELS
        except Exception:                                   # pragma: no cover
            INTENT_LABELS = {}
        ints = B.intents() or ["solid", "preserve"]
        self.intent = SegmentedControl([(k, INTENT_LABELS.get(k, k)) for k in ints],
                                       current="preserve" if "preserve" in ints else ints[0])
        g.addWidget(self.intent, 0, 3)
        g.addWidget(label("Max height", "label"), 1, 0)
        self.max_h = NumberField(minimum=1, maximum=1e6, step=50, decimals=1, optional=True, unit="µm",
                                 value=DEFAULT_MAX_HEIGHT_UM, placeholder="—")
        g.addWidget(self.max_h, 1, 1)
        g.addWidget(label("Max width", "label"), 1, 2)
        self.max_w = NumberField(minimum=1, maximum=1e6, step=500, decimals=1, optional=True, unit="µm",
                                 value=DEFAULT_MAX_WIDTH_UM, placeholder="—")
        g.addWidget(self.max_w, 1, 3)
        self.auto_scale = QCheckBox("Auto-scale instead")         # v1.3: ≤ 6 words; the rest is the tip
        self.auto_scale.setToolTip("Slice only: each model at its suggested printable scale, instead of the size "
                                   "below.")
        self.auto_scale.toggled.connect(lambda _on: self._sync())
        g.addWidget(self.auto_scale, 2, 0, 1, 4)
        g.setColumnStretch(4, 1)
        self.body.addLayout(g)
        self.size_note = label("Size defaults: about 500 µm tall and at most 8 mm wide; editable.", "caption", wrap=True)
        self.body.addWidget(self.size_note)
        prow = QHBoxLayout()                           # v1.3: one line + the ASSUMED badge; the rest
        prow.setSpacing(8)                             # (where the values come from) is its tooltip
        self.profile_lbl = label("", "muted")
        prow.addWidget(self.profile_lbl, 0)
        self.profile_tag = TagLabel("ASSUMED", "assumed", "The layer height is an estimate — [ASSUMED] in every "
                                                          "header until it is measured.")
        prow.addWidget(self.profile_tag, 0, Qt.AlignmentFlag.AlignVCenter)
        prow.addStretch(1)
        self.body.addLayout(prow)

        # ---- output
        self.body.addWidget(overline("Output"))
        orow = QHBoxLayout()
        self.out = QLineEdit("")
        self.out.setPlaceholderText("Output folder — not an input folder")   # v1.3 fix round: the files: tooltip
        self.out.setToolTip("Where the batch writes batch_state.json and batch_summary.csv / .html — not an input "
                            "folder.")
        self.out.textChanged.connect(lambda _t: self._sync())
        orow.addWidget(self.out, 1)
        self.out_btn = Button("Choose…", "secondary", icon_name="folder")
        self.out_btn.clicked.connect(self.choose_out)
        orow.addWidget(self.out_btn)
        self.body.addLayout(orow)
        self.export = QCheckBox("Keep each file's outputs")          # v1.3: ≤ 6 words; the rest: tooltip
        self.export.setToolTip("Each file's .lsp, summary and pending print record in its own sub-folder of the "
                               "output folder.")
        self.body.addWidget(self.export)
        self.force = QCheckBox("Run finished files again")
        self.force.setToolTip("Off (default): a re-run skips the files already finished and resumes the rest.")
        self.body.addWidget(self.force)
        self.status = label("", "caption", wrap=True)
        self.body.addWidget(self.status)

        foot = self.use_footer()
        self.summary_btn = Button("Open summary", "secondary", icon_name="table-2")
        self.summary_btn.clicked.connect(self.open_summary)
        self.summary_btn.setEnabled(False)
        foot.addWidget(self.summary_btn)
        foot.addStretch(1)
        self.cancel_btn = Button("Cancel batch", "danger", icon_name="octagon-x")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.hide()
        foot.addWidget(self.cancel_btn)
        self.close_btn2 = Button("Close", "ghost")
        self.close_btn2.clicked.connect(self.close_sheet)
        foot.addWidget(self.close_btn2)
        self.start_btn = Button("Start batch", "primary", icon_name="play")
        self.start_btn.clicked.connect(self.start)
        foot.addWidget(self.start_btn)
        self._sync()

    # ------------------------------------------------------------------ inputs
    def add_paths(self, paths) -> None:
        for p in paths or []:
            s = str(Path(p))
            if s and s not in self._inputs:
                self._inputs.append(s)
        self._fill_tree()
        self._sync()

    def add_files(self) -> None:
        self.add_paths(self._pick_files())

    def add_folder(self) -> None:
        d = self._pick_folder("A folder of models (its mesh files; not sub-folders)")
        if d:
            self.add_paths([d])

    def clear_inputs(self) -> None:
        if self.running():
            return
        self._inputs = []
        self._fill_tree()
        self._sync()

    def choose_out(self) -> None:
        d = self._pick_folder("Output folder for the batch")
        if d:
            self.out.setText(d)

    def _fill_tree(self) -> None:
        self.tree.clear()
        self._items = {}
        try:
            inputs, notes = B.collect_inputs(self._inputs) if self._inputs else ([], [])
        except B.BatchError as e:
            inputs, notes = [], [str(e)]
        for i in inputs:
            it = QTreeWidgetItem([i.name, "skipped" if i.skip else "waiting", i.skip or ""])
            it.setToolTip(0, str(i.path))
            self.tree.addTopLevelItem(it)
            self._items[i.key] = it
        self._collected = inputs
        n = len(inputs)
        self.count_lbl.setText(f"{n} model{'s' if n != 1 else ''}" + (f" · {'; '.join(notes)}" if notes else "")
                               if n or notes else "No models yet")

    # ------------------------------------------------------------------ settings
    def spec(self) -> Optional[B.BatchSpec]:
        prof = self._profile()
        if prof is None:
            return None
        mode = self.mode.current()
        size: dict = {}
        if self.auto_scale.isChecked() and mode == "slice":
            size["auto_scale"] = True
        else:
            if self.max_h.value() is not None:
                size["max_height"] = float(self.max_h.value())
            if self.max_w.value() is not None:
                size["max_width"] = float(self.max_w.value())
        return B.BatchSpec(mode=mode, intent=self.intent.current() if mode == "optimize" else None,
                           profile=profile_flags(prof), size=size, export=self.export.isChecked())

    def _profile_line(self) -> str:
        """The active profile in one line: "Active profile: 300 · arc diameter 30 µm · layer 2 µm · critical angle
        40°"."""
        prof = self._profile()
        if prof is None:
            return "No valid profile — fix the settings first."
        return (f"Active profile: {prof.nozzle_um} · arc diameter {prof.arc_diameter_um:g} µm · layer "
                f"{prof.layer_height_um:g} µm"
                f" · critical angle {prof.critical_angle_deg:g}°")

    def _profile_text(self) -> str:
        prof = self._profile()
        if prof is None:
            return "No valid profile — fix the settings first."
        sup = set(prof.user_supplied or ())
        parts = [f"{'arc diameter'} {prof.arc_diameter_um:g} µm", f"layer {prof.layer_height_um:g} µm [ASSUMED]",
                 f"critical angle {prof.critical_angle_deg:g}°"]
        yours = [f for f in ("arc_diameter_um", "layer_height_um", "critical_angle_deg") if f in sup]
        return (f"Active profile (the header preset and your values, as the slice uses them): preset "
                f"{prof.preset_label or prof.nozzle_um} · " + " · ".join(parts)
                + (f" — yours: {', '.join(y.split('_')[0] for y in yours)}" if yours else " — all from the preset"))

    def _sync(self) -> None:
        run = self.running()
        opt = self.mode.current() == "optimize"
        self.intent.setEnabled(opt and not run)
        self.intent.setVisible(opt)
        self.intent_lbl.setVisible(opt)
        self.auto_scale.setEnabled(not opt and not run)
        sized = not (self.auto_scale.isChecked() and not opt)
        self.max_h.setEnabled(sized and not run)
        self.max_w.setEnabled(sized and not run)
        for w in (self.add_files_btn, self.add_folder_btn, self.clear_btn, self.out, self.out_btn, self.export,
                  self.force, self.mode):
            w.setEnabled(not run)
        self.profile_lbl.setText(self._profile_line())
        self.profile_lbl.setToolTip(self._profile_text())
        self.profile_tag.setVisible(self._profile() is not None)
        why = self.start_reason()
        self.start_btn.setEnabled(not run and why is None)
        self.start_btn.setToolTip(why or "Run the batch")
        self.cancel_btn.setVisible(run)
        self.close_btn2.setVisible(not run)
        if not run and why and not self.status.text().startswith("Batch"):
            self.status.setText(why)

    def start_reason(self) -> Optional[str]:
        if not self._inputs:
            return "Add models (files or a folder)."
        if not self.out.text().strip():
            return "Choose an output folder."
        if self._profile() is None:
            return "No valid profile — fix the settings first."
        if not self._confirmed():
            return "Confirm your arc diameter, layer height and critical angle first (Settings › Process › These are my " \
                   "values) — a batch uses them for every file."
        return None

    # ------------------------------------------------------------------ run
    def running(self) -> bool:
        """From Start until the result is shown (the worker thread may already have ended while its `finished` signal
        waits in the event queue)."""
        return self._thread is not None

    def start(self) -> bool:
        if self.running() or self.start_reason() is not None:
            return False
        spec = self.spec()
        out = Path(self.out.text().strip())
        try:
            inputs, _notes = B.collect_inputs(self._inputs)
            B.check_spec(spec)
            B._check_out(out, inputs, self._inputs)                     # noqa: SLF001 — refuse before starting
        except (B.BatchError, ValueError) as e:
            self.status.setText(f"Not started: {e}")
            return False
        self._fill_tree()
        self._cancel = threading.Event()
        self.report = None
        self.summary_btn.setEnabled(False)
        self.status.setText("Batch running — one file at a time; you can keep working in the window.")
        force = self.force.isChecked()
        given = list(self._inputs)

        def work() -> None:
            rep, err = None, ""
            try:
                rep = B.run_batch(spec, inputs, out, given=given, force=force, progress=self.bridge.event.emit,
                                  cancel=self._cancel)
            except Exception as e:                                      # shown in the sheet, never a crash
                err = f"{e.__class__.__name__}: {e}" if not isinstance(e, B.BatchError) else str(e)
            self.bridge.finished.emit(rep, err)
        self._thread = threading.Thread(target=work, name="ajslice-batch", daemon=True)
        self._thread.start()
        from .tasks import track
        track(self._thread, self._cancel.set)       # 1.9: the app's teardown cancels a running batch and waits for it
        self._sync()
        return True

    def cancel(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
            self.status.setText("Cancelling — the running job is being stopped …")

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Tests: block until the worker thread ends (the result is shown once the event loop runs)."""
        t = self._thread
        if t is not None:
            t.join(timeout)
        return t is None or not t.is_alive()

    def _on_event(self, ev: dict) -> None:
        it = self._items.get(ev.get("key") or "")
        k = ev.get("kind")
        if it is not None and k in ("skip", "job_start", "job_progress", "job_done"):
            st = ev.get("status") or ""
            it.setText(1, STATUS_TEXT.get(st, st) + (" (earlier)" if k == "skip" and st in B.FINISHED else ""))
            msg = ev.get("message") or ""
            it.setText(2, msg)
            it.setToolTip(2, msg)
            if k == "job_start":
                self.tree.scrollToItem(it)
        if k == "start" and ev.get("notes"):
            self.status.setText("Batch running — " + "; ".join(ev["notes"]))

    def _on_finished(self, rep, err: str) -> None:
        self._thread = None
        self.report = rep
        if rep is None:
            self.status.setText(f"Batch not run: {err}")
        else:
            c = rep.counts()
            txt = ", ".join(f"{v} {STATUS_TEXT.get(k, k)}" for k, v in sorted(c.items()))
            self.status.setText(("Batch cancelled — " if rep.cancelled else "Batch finished — ") + txt
                                + f". Summary: {rep.html}")
            self.summary_btn.setEnabled(rep.html.is_file())
            if not rep.cancelled and rep.html.is_file():
                self.open_summary()
            if self._toast:
                self._toast("ok" if not rep.cancelled else "info", ("Batch cancelled" if rep.cancelled else
                                                                     "Batch finished") + f" — {txt}")
        self._sync()

    def open_summary(self) -> None:
        if self.report is not None and self.report.html.is_file():
            self._open_url(str(self.report.html))

    def close_sheet(self) -> None:
        if self.running():
            self.status.setText("The batch is running — Cancel it first, or let it finish (closing would leave it "
                                "running unseen).")
            return
        super().close_sheet()
