"""
ajslice.gui.library — the Library page and the save-to-library form (v0.8, module).

The Streamlit `mode_library`: the root folder (`--library DIR`, `$AJSLICE_LIBRARY`, remembered), *Save current
design* (category, name, notes → `H.save_to_library` → the next frozen `vNN`), and the browser: search, the versions
table, a version's preview (contact sheet), `StructureLibrary.verify` (SHA256SUMS), its plan facts, its files (Save a
copy… / Show in folder), the provenance lines and design.json.  Nothing here edits or deletes a version (design rule).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QSizePolicy,
                               QSpacerItem, QSplitter,
                               QVBoxLayout, QWidget)

from ..services import helpers as H
from . import adapters as A
from . import tokens as T
from .sheets import Sheet
from .widgets import (Banner, Button, Card, CollapsibleSection, DataTable, ElideLabel, IconButton, KeyValueList,
                      ParamRow, RowsModel, SearchField, StatusChip, StatusLine, clear_layout, label, overline)

SP = T.SPACE
LIB_COLUMNS = [("category", "category", "text"), ("name", "name", "text"), ("v", "version", "mono"),
               ("created_at", "created", "mono"), ("n_layers", "layers", "int"), ("n_columns", "columns", "int"),
               ("n_paths", "paths", "int"), ("predicted_features", "features", "int"),
               ("worst_flag", "worst", "sev"), ("overhang_fraction", "overhang", "num"), ("notes", "notes", "text")]


def default_library_root() -> Path:
    """$AJSLICE_LIBRARY, else <repo>/library when run from the source tree, else ./library (the Streamlit rule)."""
    env = os.environ.get("AJSLICE_LIBRARY")
    if env:
        return Path(env).expanduser()
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "pyproject.toml").is_file():
        return pkg_root / "library"
    return Path.cwd() / "library"


def next_version_text(root: Path, category: str, name: str) -> str:
    """'v03' — the version a save would create (read-only; folders are made by the first save)."""
    from ..library import StructureLibrary
    try:
        lib = StructureLibrary(root, create=False)
        return lib.version_dirname(lib.next_version(category, name))
    except Exception:
        return "v01"


class SaveForm(QWidget):
    """Category · design name · notes · Save as vNN (the page's card and the Ctrl+Shift+S sheet)."""

    saveRequested = Signal(str, str, str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        from ..library import DEFAULT_CATEGORIES
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.none = label("generate or slice a design first", "muted")
        lay.addWidget(self.none)
        self.cat = QComboBox()
        self.cat.addItems(list(DEFAULT_CATEGORIES))
        self.cat.currentTextChanged.connect(lambda _t: self.refresh_version())
        self.name = QLineEdit()
        self.name.textEdited.connect(lambda _t: self.refresh_version())
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("optional")
        self.rows = [ParamRow("lib_cat", "Category", self.cat, field_w=170),
                     ParamRow("lib_name", "Design name", self.name, field_w=0),
                     ParamRow("lib_notes", "Notes", self.notes, field_w=0)]
        for r in self.rows:
            lay.addWidget(r)
        self.save = Button("Save new version", "primary", icon_name="save",
                           tooltip="Writes the .lsp, the DXF archive, plan.json, summary.json and the contact sheet as "
                                   "the next frozen version (Ctrl+Shift+S).")
        self.save.clicked.connect(lambda: self.saveRequested.emit(self.cat.currentText(), self.name.text().strip(),
                                                                  self.notes.text()))
        lay.addWidget(self.save, 0, Qt.AlignmentFlag.AlignLeft)
        self.msg = label("", "caption", wrap=True)
        lay.addWidget(self.msg)
        self._root: Optional[Path] = None
        self.set_plan(None, None)

    def set_root(self, root: Path) -> None:
        self._root = Path(root)
        self.refresh_version()

    def set_plan(self, plan, root: Optional[Path]) -> None:
        if root is not None:
            self._root = Path(root)
        ok = plan is not None and bool(plan.columns or plan.paths)
        self._ok = ok
        self.none.setVisible(not ok)
        for r in self.rows:
            r.setVisible(ok)
        self.save.setVisible(ok)
        if ok:
            cats = [self.cat.itemText(i) for i in range(self.cat.count())]
            dc = H.default_category(plan)
            self.cat.setCurrentIndex(cats.index(dc) if dc in cats else 0)
            self.name.setText(plan.name)
            self.notes.setText("")
        self.refresh_version()

    def refresh_version(self) -> None:
        """"Save as vNN" — also before the form is first shown (a sheet's first open: QA #8)."""
        if self._root is None or not getattr(self, "_ok", False):
            return
        v = next_version_text(self._root, self.cat.currentText(), self.name.text().strip() or "x")
        self.save.setText(f"Save as {v}")

    def set_busy(self, on: bool) -> None:
        self.save.setEnabled(not on)
        if on:
            self.save.setText("Saving…")
        else:
            self.refresh_version()


class SaveSheet(Sheet):
    """Ctrl+Shift+S: the save form as a sheet (the library page has the same form)."""

    def __init__(self, host: QWidget) -> None:
        super().__init__(host, "Save to library", width=520,
                         subtitle="Each save makes the next version; older versions are frozen.")
        self.subtitle.setToolTip("Saving always creates the next version; older versions are frozen and checked "
                                 "against their SHA256SUMS.")
        self.root_lbl = label("", "code", wrap=True)
        self.body.addWidget(self.root_lbl)
        self.form = SaveForm()
        self.body.addWidget(self.form)
        self.body.addStretch(1)

    def set_context(self, plan, root: Path) -> None:
        self.root_lbl.setText(f"Library: {root}")
        self.form.set_plan(plan, root)


class LibraryPage(QWidget):
    """The centre page in Library mode."""

    rootChanged = Signal(str)

    def __init__(self, *, save_copy: Callable, show_folder: Callable, pick_folder: Callable,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._save_copy, self._show_folder, self._pick = save_copy, show_folder, pick_folder
        self.setObjectName("LibraryPage")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QFrame(self)
        head.setProperty("role", "panel-head")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(20, 14, 20, 12)
        hl.setSpacing(6)
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(label("Structure library", "heading"))
        r1.addSpacing(12)
        self.root = QLineEdit(str(default_library_root()))
        self.root.setToolTip("Layout <root>/<category>/<name>/vNN/. Saving always creates the next vNN; older versions "
                             "are frozen — nothing here edits or deletes a version, and SHA256SUMS.txt shows if "
                             "one was edited outside the app.")
        self.root.editingFinished.connect(self._root_edited)
        r1.addWidget(self.root, 1)
        b = Button("Browse…", "secondary", icon_name="folder-open")
        b.clicked.connect(self._browse)
        r1.addWidget(b)
        hl.addLayout(r1)
        note = label("Each save makes the next version; older versions are frozen.", "caption", wrap=True)
        note.setToolTip("Saving always creates the next version; older versions are frozen and checked against their "
                        "SHA256SUMS.")                  # v1.3 (item 3): one line + its tooltip
        hl.addWidget(note)
        outer.addWidget(head)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.split = split
        # list
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(20, 14, 12, 16)
        ll.setSpacing(8)
        sr = QHBoxLayout()
        self.search = SearchField("Search name, category, notes, STL, files")
        self._st = QTimer(self)
        self._st.setSingleShot(True)
        self._st.setInterval(200)
        self._st.timeout.connect(self.refresh)
        self.search.textChanged.connect(lambda _t: self._st.start())
        sr.addWidget(self.search, 1)
        self.count = label("", "caption")
        sr.addWidget(self.count)
        ll.addLayout(sr)
        self.empty = Banner("info", "")
        self.empty.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)   # v1.4 (R22): one line
        ll.addWidget(self.empty)
        self.model = RowsModel(LIB_COLUMNS, decimals={"overhang_fraction": 4})
        self.table = DataTable(self.model)
        self.table.rowActivated.connect(self._pick_row)
        self.table.selectionModel().currentRowChanged.connect(
            lambda cur, _prev: self._pick_row(self.model.row(self.table._proxy.mapToSource(cur).row()))
            if cur.isValid() else None)
        ll.addWidget(self.table, 1)
        ll.addItem(QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))   # (an empty list: top)
        split.addWidget(left)
        # detail
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 14, 20, 16)
        rl.setSpacing(12)
        self.save_card = Card("Save current design")
        self.save_form = SaveForm()
        self.save_card.body.addWidget(self.save_form)
        rl.addWidget(self.save_card)
        self.detail = Card("Version")
        self.d_title = label("Select a version", "muted")
        self.detail.body.addWidget(self.d_title)
        self.d_preview = QLabel()
        self.d_preview.setProperty("role", "thumb")
        self.d_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.d_preview.setMinimumHeight(140)
        self.d_preview.setMaximumHeight(228)
        self.d_preview.hide()
        self.detail.body.addWidget(self.d_preview)
        self.d_verify = StatusChip("ok")
        self.d_verify.hide()
        self.detail.body.addWidget(self.d_verify)
        self.d_problems = QVBoxLayout()
        self.detail.body.addLayout(self.d_problems)
        self.d_facts = KeyValueList(label_w=110)
        self.detail.body.addWidget(self.d_facts)
        self.d_files_head = overline("Files")
        self.d_files_head.hide()
        self.detail.body.addWidget(self.d_files_head)
        self.d_files = QVBoxLayout()
        self.d_files.setSpacing(2)
        self.detail.body.addLayout(self.d_files)
        self.d_prov = CollapsibleSection("Provenance lines", expanded=False)
        self.d_prov_text = QPlainTextEdit()
        self.d_prov_text.setProperty("role", "log")
        self.d_prov_text.setReadOnly(True)
        self.d_prov_text.setMinimumHeight(120)
        self.d_prov.body.addWidget(self.d_prov_text)
        self.d_prov.hide()
        self.detail.body.addWidget(self.d_prov)
        self.d_json = CollapsibleSection("The design's record", expanded=False)   # v1.3 fix round: its file: tip
        self.d_json.setToolTip("design.json — the entry's own record, as written")
        self.d_json_text = QPlainTextEdit()
        self.d_json_text.setProperty("role", "log")
        self.d_json_text.setReadOnly(True)
        self.d_json_text.setMinimumHeight(160)
        self.d_json.body.addWidget(self.d_json_text)
        self.d_json.hide()
        self.detail.body.addWidget(self.d_json)
        rl.addWidget(self.detail)
        rl.addStretch(1)
        from .inspector import _scroll
        split.addWidget(_scroll(right))
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([700, 420])
        outer.addWidget(split, 1)
        self._entries: list[dict] = []
        self.current: Optional[dict] = None

    def resizeEvent(self, ev) -> None:
        """Narrow (< 900 px): the versions above the detail; wide: side by side."""
        super().resizeEvent(ev)
        want = Qt.Orientation.Vertical if self.width() < 900 else Qt.Orientation.Horizontal
        if self.split.orientation() != want:
            self.split.setOrientation(want)
            total = self.split.height() if want == Qt.Orientation.Vertical else self.split.width()
            self.split.setSizes([int(total * 0.4), int(total * 0.6)] if want == Qt.Orientation.Vertical
                                else [int(total * 0.6), int(total * 0.4)])

    # ------------------------------------------------------------------ root
    def root_path(self) -> Path:
        return Path(self.root.text().strip() or str(default_library_root())).expanduser()

    def set_root(self, root: str) -> None:
        self.root.setText(str(root))
        self.save_form.set_root(self.root_path())
        self.refresh()

    def _root_edited(self) -> None:
        self.save_form.set_root(self.root_path())
        self.rootChanged.emit(str(self.root_path()))
        self.refresh()

    def _browse(self) -> None:
        d = self._pick("Library root", str(self.root_path()))
        if d:
            self.root.setText(str(d))
            self._root_edited()

    # ------------------------------------------------------------------ list
    def refresh(self, select: Optional[tuple] = None) -> None:
        from ..library import StructureLibrary
        root = self.root_path()
        q = self.search.text().strip()
        entries: list[dict] = []
        err = None
        if root.is_dir():
            try:
                lib = StructureLibrary(root, create=False)      # folders are made by the first save, not by browsing
                entries = lib.search(q) if q else lib.list()
            except Exception as exc:
                err = f"{exc.__class__.__name__}: {exc}"
        self._entries = entries
        rows = []
        for e in entries:
            d = {k: e.get(k) for k in ("category", "name", "version", "created_at", "n_layers", "n_columns", "n_paths",
                                       "predicted_features", "worst_flag", "overhang_fraction", "notes")}
            d["v"] = f"v{int(e.get('version') or 0):02d}"
            d["worst_flag"] = str(d.get("worst_flag") or "").lower() or None
            rows.append(d)
        self.model.set_rows(rows)
        self.count.setText(f"{len(rows):,} version(s)" if rows else "")
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        if err:
            self.empty.set("fail", A.esc(err))
        elif not rows:
            # v1.4 (R22): how to fill it, said once; the folder is the tooltip
            self.empty.set("info", A.esc("Nothing saved yet — Save current design (right) adds the design on screen."
                                         if not q else f"Nothing matches “{q}”."))
            self.empty.setToolTip(f"Library folder: {root}")
        if rows:
            want = select or (rows[-1]["category"], rows[-1]["name"], rows[-1]["version"])
            for i, r in enumerate(rows):
                if (r["category"], r["name"], r["version"]) == tuple(want):
                    idx = self.table._proxy.mapFromSource(self.model.index(i, 0))
                    self.table.selectRow(idx.row())
                    self._pick_row(r)
                    break
        else:
            self._show_none()

    def _show_none(self) -> None:
        self.current = None
        self.d_title.setText("Select a version")
        self.d_title.setProperty("role", "muted")
        for w in (self.d_preview, self.d_verify, self.d_files_head, self.d_prov, self.d_json):
            w.hide()
        self.d_facts.clear()
        clear_layout(self.d_files)
        clear_layout(self.d_problems)

    def _pick_row(self, r: dict) -> None:
        from ..library import StructureLibrary
        if not r:
            return
        lib = StructureLibrary(self.root_path(), create=False)
        try:
            d = lib.get(r["category"], r["name"], r["version"])
        except Exception as exc:
            self._show_none()
            self.d_title.setText(f"cannot read the version: {exc}")
            return
        self.current = d
        tag = f"{r['category']}/{r['name']}/v{int(r['version']):02d}"
        self.d_title.setText(tag)
        self.d_title.setProperty("role", "title")
        from ..gui import style as S
        S.repolish(self.d_title)
        if d.get("preview_path"):
            pm = QPixmap(d["preview_path"])
            self.d_preview.setPixmap(pm.scaled(max(200, self.d_preview.width() - 4), 220,
                                               Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))
            self.d_preview.setToolTip("contact sheet")
            self.d_preview.show()
        else:
            self.d_preview.hide()
        bad = lib.verify(r["category"], r["name"], r["version"])
        clear_layout(self.d_problems)
        if bad:
            self.d_verify.set_status("fail", "SHA256SUMS mismatch")
            for b in bad:
                self.d_problems.addWidget(StatusLine("fail", A.esc(b), small=True))
        else:
            self.d_verify.set_status("ok", "SHA256SUMS verified (frozen)")
        self.d_verify.show()
        self.d_facts.clear()
        plan = d.get("plan") or {}
        for k in ("n_layers", "n_columns", "n_paths", "passes", "predicted_features", "worst_flag"):
            if k in plan:
                self.d_facts.add(k.replace("_", " "), A.fmt_num(plan[k]))
        if d.get("created_at"):                         # v1.3 fix round (2026-11-07): a date in words; ISO: tip
            self.d_facts.add("created", A.when_text(d["created_at"]), tooltip=str(d["created_at"]))
        if d.get("notes"):
            self.d_facts.add("notes", str(d["notes"]), mono=False)
        clear_layout(self.d_files)
        files = [Path(fp) for fp in d.get("file_paths") or [] if Path(fp).is_file()]
        self.d_files_head.setVisible(bool(files))
        for p in files:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(6)
            nm = ElideLabel(p.name, "code")
            nm.setToolTip(str(p))
            rl.addWidget(nm, 1)
            b1 = IconButton("download", f"Save a copy of {p.name}…", size=15)
            b1.clicked.connect(lambda _=False, p=p: self._save_copy(p))
            b2 = IconButton("folder-open", "Show in folder", size=15)
            b2.clicked.connect(lambda _=False, p=p: self._show_folder(p))
            rl.addWidget(b1)
            rl.addWidget(b2)
            self.d_files.addWidget(row)
        self.d_prov.setVisible(bool(d.get("provenance")))
        self.d_prov_text.setPlainText("\n".join(d.get("provenance") or []))
        self.d_json.show()
        self.d_json_text.setPlainText(json.dumps({k: d[k] for k in ("notes", "created_at", "profile", "files", "versions")
                                                  if k in d}, indent=2, default=str, ensure_ascii=False))

    def entries(self) -> list[dict]:
        return list(self._entries)
