"""
ajslice.gui.g4_bridge — Preset + ink library, PDF print report, user guide + F1 / ⓘ, and print records mixin.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMenu, QToolButton, QVBoxLayout, QWidget

from ..services import helpers as H
from . import adapters as A
from .widgets import IconButton, label

NO_INK = "Ink: none"
log = logging.getLogger("ajslice.gui")


class _G4CloseWatch(QObject):
    """After a Close the window accepted (it is hidden), its preset library's entries leave the in-memory preset
    table (a Close the window refused — Export / Discard / Cancel — keeps them)."""

    def __init__(self, win, lib) -> None:
        super().__init__(win)
        self.win, self.lib = win, lib
        win.installEventFilter(self)

    def eventFilter(self, obj, ev) -> bool:             # noqa: N802 — Qt's name
        from PySide6.QtCore import QEvent
        if obj is self.win and ev.type() == QEvent.Type.Close:
            QTimer.singleShot(0, self._after)
        return False

    def _after(self) -> None:
        try:
            if not self.win.isVisible():
                self.lib.unregister()
        except RuntimeError:                             # the window is gone already
            self.lib.unregister()


class V11G4Mixin:
    """Presets & inks, PDF print report, user guide (F1 / ⓘ), and print records wiring for MainWindow."""

    def _init_v11_g4(self) -> None:
        from PySide6.QtGui import QKeySequence as _QKS
        from . import presets_page as PG
        from .help import HelpLinks, info_button
        from .records_page import RecordsSettings
        root = None
        if self.prefs.temporary and not os.environ.get(PG.ENV_DATA):
            try:                                # tests / screenshots: never the user's app data
                root = Path(self.prefs.s.fileName()).parent / "ajslice_data"
            except Exception:
                import tempfile
                root = Path(tempfile.mkdtemp(prefix="ajslice_data_"))
        self.presets = PG.PresetLibrary(root)
        self.inks = PG.InkLibrary(root)
        lib = self.presets
        self.destroyed.connect(lambda *_a: lib.unregister())
        self._g4_close_watch = _G4CloseWatch(self, lib)      # a closed window's presets leave the in-memory table
        self._presets_sheet = None
        self._records_sheet = None
        self._help = None
        self._g4_exports: dict = {}             # plan key → {"lsp", "files", "pending"} of its last export
        self._g4_ink: Optional[str] = None
        self._g4_sync_presets()
        want = self.prefs.get("settings/nozzle")    # a user preset picked last time (registered only now)
        if want is not None and str(want) != str(self.settings.nozzle()) and want in lib.registered():
            self.settings.set_nozzle(want)
        self.struct_card.fit_table_source = lambda: lib.merged_table_file()
        self.struct_card.fitted.connect(self._g4_coupon_fitted)
        # menu: Presets & inks…, Report…, Log this print…, Prints…, User guide (F1); Keyboard shortcuts → Ctrl+/
        self.a_presets = self._act("Presets && inks…", lambda: self.open_presets(), icon="sliders-horizontal",
                                   tip="The preset library (built-in and yours) and your inks")
        self.a_report = self._act("Report…", lambda: self.open_report(), icon="file-text",
                                  tip="A PDF print report of the design on screen")
        self.a_log = self._act("Log this print…", lambda: self.open_log(), icon="file-text",
                               tip="Append ONE row to your registry/prints.csv after you confirm it")
        self.a_prints = self._act("Prints…", lambda: self.open_prints(), icon="table-2",
                                  tip="The prints logged in registry/prints.csv, newest first")
        self.a_runs = self._act("Print runs…", lambda: self.open_runs(), icon="sliders-horizontal",
                                tip="A run record per print, and a preset fitted across runs")
        self.a_help = self._act("User guide", lambda: self.open_help(self.help_context()), ["F1"], icon="book-open",
                                tip="The user guide at the section for what is on screen (F1)")
        self.a_keys.setShortcuts([_QKS("Ctrl+/")])
        self.a_keys.setToolTip("Keyboard shortcuts (Ctrl+/) — F1 opens the user guide")
        m = self.menu
        acts = m.actions()

        def before(anchor, new) -> None:
            m.insertAction(anchor, new) if anchor in acts else m.addAction(new)
        i = acts.index(self.a_save_lib) if self.a_save_lib in acts else -1
        nxt = acts[i + 1] if 0 <= i < len(acts) - 1 else None
        for a in (self.a_report, self.a_log, self.a_prints, self.a_runs):
            m.insertAction(nxt, a) if nxt is not None else m.addAction(a)
        before(self.a_calib_images, self.a_presets)
        before(self.a_keys, self.a_help)
        if hasattr(self, "_fill_tools_menu"):
            self._fill_tools_menu()
        # Settings › Records (the registry folder) and Settings › Ink's picker
        self.records_settings = None
        if hasattr(self.settings, "_body"):
            self.records_settings = RecordsSettings(self.prefs, pick_folder=lambda: self.dialogs.folder(
                "The registry folder (prints.csv, inks.csv)", self._start_dir("records")), parent=self)
            self.records_settings.install(self.settings)
            self.records_settings.changed.connect(lambda _f: self._g4_inks_changed())
            self.records_settings.openPrints.connect(self.open_prints)
            self.records_settings.openRuns.connect(self.open_runs)
            try:
                folds = json.loads(self.prefs.get("settings/groups", "{}") or "{}")
                if "records" in folds:
                    self.records_settings.section.set_expanded(bool(folds["records"]), emit=False)
            except (ValueError, TypeError):
                pass
            self._g4_build_ink_picker()
        # the header's ink button
        h = self.header
        self.ink_btn = IconButton("flask-conical", "The ink (your ink table): the Electrode card and the print record",
                                  role="header", text=NO_INK)
        self.ink_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.ink_menu = QMenu(self.ink_btn)
        self.ink_menu.aboutToShow.connect(self._g4_fill_ink_menu)
        self.ink_btn.setMenu(self.ink_menu)
        hl = h.layout()
        hl.insertWidget(hl.indexOf(h.preset_tag) + 1, self.ink_btn)
        # ⓘ on the panels and on every sheet
        sh = self.settings
        if hasattr(sh, "_changed_lbl"):
            from .help import find_layout
            lay = find_layout(sh._changed_lbl.parentWidget().layout(), sh._changed_lbl)
            if lay is not None:
                lay.addWidget(info_button("profile", self.open_help, sh))
        self.inspector.tabs.setCornerWidget(info_button("quick-start", lambda _k: self.open_help(self.help_context()),
                                                        self.inspector.tabs), Qt.Corner.TopRightCorner)
        self._g4_links = HelpLinks(self.centralWidget(), self.open_help)
        self._g4_links.on_show = self._g4_sheet_shown
        self.settings.inkChanged.connect(self._g4_ink_fields_edited)
        sel = self.inks.selected
        if sel:
            self.select_ink(sel, save=False)
        if self.inks.migrated:
            msg = self.inks.migrated
            QTimer.singleShot(600, lambda: self.toast("info", f"Inks: {msg}"))

    # ---- presets
    def _g4_sync_presets(self) -> None:
        """New user presets → the settings combo and the header menu (the in-memory table has them)."""
        combo = getattr(self.settings, "preset_combo", None)
        if combo is not None:
            have = {combo.itemData(i) for i in range(combo.count())}
            for n in H.nozzle_options():
                if n not in have:
                    combo.addItem(A.preset_short(n), n)
                    combo.setItemData(combo.count() - 1, A.preset_label(n), Qt.ItemDataRole.ToolTipRole)
        self._fill_presets()

    def open_presets(self, tab: str = "presets") -> Any:
        from .presets_page import PresetsSheet
        if self._presets_sheet is None:
            sh = PresetsSheet(self.centralWidget(), presets=self.presets, inks=self.inks,
                              inks_csv=lambda: self.records_settings.inks_csv() if self.records_settings else None,
                              current=lambda: self.settings.nozzle(),
                              open_path=lambda *a: self.dialogs.open_path(*a),
                              save_path=lambda t, name, f: self.dialogs.save_path(
                                  t, str(Path(self._start_dir("preset")) / name), f),
                              toast=self.toast, set_registry=self._g4_choose_registry)
            sh.useRequested.connect(self._g4_use_preset)
            sh.inkSelected.connect(lambda i: self.pick_ink(i))
            sh.inkValuesChanged.connect(self._g4_ink_table_changed)
            sh.presetSaved.connect(lambda _pid: self._g4_sync_presets())     # the ink form saved a preset
            self._presets_sheet = sh
        self._g4_sync_presets()
        self._presets_sheet.refresh()
        self._presets_sheet.open_tab(tab)
        self._presets_sheet.open_sheet()
        return self._presets_sheet

    def _g4_undoable(self, fn: Callable[[], Any]) -> Any:
        """Run `fn` (a profile change: Use a preset, pick an ink) as ONE undo step of the recorder."""
        u = getattr(self, "undo", None)
        if u is None:
            return fn()
        from .undo import Command, diff_keys, label_for
        before = u.snapshot()
        with u.suspended():
            out = fn()
        after = u.snapshot()
        keys = tuple(k for k in diff_keys(before, after) if not k.startswith("design_dirty"))
        if keys:
            u.stack.push(Command(text=label_for(keys, before, after, self), kind="edit", before=before, after=after,
                                 keys=keys), coalesce=False)
            u.pushed.emit(u.stack.undo_text(), False)
        return out

    def _g4_use_preset(self, pid) -> None:
        self._g4_sync_presets()
        self._g4_undoable(lambda: self.settings.set_nozzle(pid))
        self.toast("ok", f"Preset {pid} is the active profile — every value restarted from it; confirm your three "
                         "values (Settings › Process).")

    def _g4_save_fit(self, entry: dict, base, *, family: str, origin: str, source: dict, where=None) -> Any:
        from .presets_page import PresetError, family_of
        from .widgets import StatusLine
        try:
            info, created = self.presets.fit_version(lambda pid, tp: {"presets": {pid: entry}}, base,
                                                     family=family_of(family), origin=origin, source=source)
        except (PresetError, OSError, KeyError) as e:
            if where is not None:
                where.addWidget(StatusLine("warn", A.esc(f"Not saved as a preset: {e}"), small=True))
            return None
        self._g4_sync_presets()
        if self._presets_sheet is not None:
            self._presets_sheet.refresh(select=info.id)
        txt = (f"Saved as preset {info.id} in your preset library (a new version — earlier ones are kept): pick it in "
               "the header, or Presets & inks…" if created else
               f"Same values as preset {info.id} (already in your library) — no new version.")
        if where is not None:
            where.addWidget(StatusLine("ok", A.esc(txt), small=True))
        self.toast("ok", txt)
        return info

    def _g4_coupon_fitted(self, kind: str) -> Any:
        """Parametric › Coupon / Joint › Fit: its new entry → the next version of the preset id typed there."""
        import datetime as _dt
        import hashlib as _hl
        card = self.struct_card
        res = card.fit_result()
        if not res:
            return None
        _lines, table_json, pid = res
        try:
            table = json.loads(table_json)
            entry = table["presets"][pid or "300-measured"]
        except (ValueError, KeyError):
            return None
        text = getattr(card, "_sheet_text", "") or ""
        src = {"kind": "joint coupon" if kind == "joint" else "coupon", "date": _dt.date.today().isoformat(),
               "sha256": _hl.sha256(text.encode("utf-8")).hexdigest() if text else None,
               "sheet": card.sheet_name.text() if hasattr(card, "sheet_name") else ""}
        base = (card.coupon or {}).get("preset") if kind == "joint" else card.nozzle
        return self._g4_save_fit(entry, base or card.nozzle, family=pid or "300-measured",
                                 origin=f"{src['kind']} fit", source=src, where=card.fit_lines)

    def _g4_photo_fitted(self, csv_path: str, kind: str) -> Any:
        """Calibrate from images › Fit this sheet → the next version of `<base>-measured`."""
        import datetime as _dt
        from .presets_page import family_of, sha256_path
        base = self.settings.nozzle()
        fam = family_of(str(base))
        fam = fam if fam.endswith("-measured") else f"{fam}-measured"
        p = Path(csv_path)
        sha = sha256_path(p)
        note = f"from images: {p.name} (sha256 {str(sha)[:12]}…), {_dt.date.today().isoformat()}"
        try:
            if kind == "joint":
                import importlib
                jc = importlib.import_module("ajslice.joint_coupon")
                r = jc.fit_joint(p.read_text(encoding="utf-8-sig"))
                d = dict(r if isinstance(r, dict) else vars(r))
                vals = {k: d.get(k) for k in ("joint_min_gap_um", "joint_max_span_um", "joint_fit_um")}
                fn = (lambda pid, tp: jc.joint_preset_table(vals, base, preset_id=pid, table_path=tp))
            else:
                from ..calibration import fit, preset_table
                res = fit(p)
                fn = (lambda pid, tp: preset_table(res, base, preset_id=pid, table_path=tp))
            info, created = self.presets.fit_version(fn, base, family=fam, origin="photo fit", source_note=note,
                                                     source={"kind": "photos", "sheet": str(p), "sha256": sha,
                                                             "date": _dt.date.today().isoformat()})
        except Exception as e:
            sh = getattr(self, "_calib_sheet", None)
            if sh is not None:
                from .widgets import StatusLine
                sh.fit_lines.addWidget(StatusLine("warn", A.esc(f"Not saved as a preset: {e}"), small=True))
            return None
        self._g4_sync_presets()
        sh = getattr(self, "_calib_sheet", None)
        txt = (f"Saved as preset {info.id} (a new version; from {p.name}) — pick it in the header or Presets & "
               "inks…" if created else f"Same values as preset {info.id} — no new version.")
        if sh is not None:
            from .widgets import StatusLine
            sh.fit_lines.addWidget(StatusLine("ok", A.esc(txt), small=True))
        self.toast("ok", txt)
        return info

    # ---- inks
    def _g4_choose_registry(self) -> None:
        if self.records_settings is not None:
            self.records_settings.choose()

    def _g4_ink_ids(self) -> list:
        """The user's inks (the rows of the ink table): the header and Settings › Ink offer them first."""
        return list(self.inks.ink_ids())

    def _g4_builtin_ink_ids(self) -> list:
        """The built-in ink records (read only) the header and Settings › Ink offer after the user's."""
        mine = set(self.inks.ink_ids())
        return [i for i in self.inks.builtin_ids() if i not in mine]

    def _g4_registry_ink_ids(self) -> list:
        from .presets_page import read_inks_csv
        rows, _p = read_inks_csv(self.records_settings.inks_csv() if self.records_settings else None)
        return [r["ink_id"] for r in rows]

    def _g4_record_ink_ids(self) -> list:
        """The print record's ink_id choices: the ink table's, then inks.csv's."""
        out = list(self._g4_ink_ids())
        return out + [i for i in self._g4_registry_ink_ids() if i not in out]

    def _g4_build_ink_picker(self) -> None:
        """Settings › Ink: an ink of the user's ink table or none (session values)."""
        from PySide6.QtWidgets import QComboBox, QLabel
        g = self.settings._groups.get("ink")                          # noqa: SLF001
        if g is None:
            return
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(22, 2, 0, 4)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(label("Ink (your ink table)", "label"))
        top.addStretch(1)
        from .widgets import Button
        b = Button("Inks…", "link", tooltip="Presets & inks › Inks: your ink table")
        b.clicked.connect(lambda: self.open_presets("inks"))
        top.addWidget(b)
        lay.addLayout(top)
        self.ink_combo = QComboBox()
        self.ink_combo.setToolTip("An ink of your ink table (Presets & inks › Inks): its dried density, solids "
                                  "fraction and active fraction come from its row — or none: the values below are for "
                                  "this session only")
        self.ink_combo.activated.connect(lambda _i: self.pick_ink(self.ink_combo.currentData()))
        lay.addWidget(self.ink_combo)
        w.search_text = "ink inks csv registry density solids active electrode".casefold()
        w.matches = lambda q, ww=w: not q or q.casefold() in ww.search_text
        g.body.insertWidget(0, w)
        self.settings._group_rows["ink"].insert(0, w)                 # noqa: SLF001
        self._ink_note = next((lb for lb in g.findChildren(QLabel) if lb.text().startswith("Kept for this session")),
                              None)
        self._g4_fill_ink_combo()

    def _g4_fill_ink_combo(self) -> None:
        c = getattr(self, "ink_combo", None)
        if c is None:
            return
        c.blockSignals(True)
        c.clear()
        c.addItem("none — values for this session only", None)
        for i in self._g4_ink_ids():
            c.addItem(i, i)
        for i in self._g4_builtin_ink_ids():                  # the built-in ink records, read only
            c.addItem(f"{i} · built-in", i)
        j = c.findData(self._g4_ink)
        c.setCurrentIndex(max(0, j))
        c.blockSignals(False)

    def _g4_fill_ink_menu(self) -> None:
        m = self.ink_menu
        m.clear()
        ids = self._g4_ink_ids()
        a = m.addAction("No ink (values for this session only)")
        a.setCheckable(True)
        a.setChecked(self._g4_ink is None)
        a.triggered.connect(lambda _=False: self.pick_ink(None))
        if ids:
            m.addSeparator()
        for i in ids:
            miss = self.inks.missing(i)
            a = m.addAction(i + ("   · [MISSING] values" if miss else ""))
            a.setCheckable(True)
            a.setChecked(i == self._g4_ink)
            a.triggered.connect(lambda _=False, i=i: self.pick_ink(i))
        m.addSeparator()
        builtin = self._g4_builtin_ink_ids()                  # the built-in ink records, read only
        for i in builtin:
            a = m.addAction(f"{i}   · built-in")
            a.setCheckable(True)
            a.setChecked(i == self._g4_ink)
            a.triggered.connect(lambda _=False, i=i: self.pick_ink(i))
        if builtin:
            m.addSeparator()
        if not ids:
            a = m.addAction("No inks in your ink table yet — add one…")
            a.triggered.connect(lambda _=False: self.open_presets("inks"))
        a = m.addAction("Inks…")
        a.triggered.connect(lambda _=False: self.open_presets("inks"))

    def _g4_ink_table_changed(self, ink_id: str) -> None:
        """A row of the ink table was added, edited or deleted."""
        if ink_id and ink_id == self._g4_ink:
            self.select_ink(ink_id if ink_id in self.inks.ink_ids() else None, save=ink_id not in self.inks.ink_ids())
        self._g4_fill_ink_combo()

    def _g4_inks_changed(self) -> None:
        self._g4_fill_ink_combo()
        if self._presets_sheet is not None:
            self._presets_sheet.refresh_inks()
        if self._records_sheet is not None:
            self._records_sheet._sync_registry()                   # noqa: SLF001

    def pick_ink(self, ink_id: Optional[str]) -> None:
        """The user picks an ink (the header, Settings › Ink, the Inks tab): one undo step."""
        self._g4_undoable(lambda: self.select_ink(ink_id))

    def _g4_known_inks(self) -> set:
        return set(self.inks.all_ids())

    def select_ink(self, ink_id: Optional[str], *, save: bool = True) -> None:
        """The header's ink: its values into Settings › Ink → the Electrode card and the print record."""
        ink_id = ink_id or None
        self._g4_ink = ink_id
        if save:
            self.inks.select(ink_id)
        st = self.settings
        st.library_ink = ink_id
        if ink_id:
            st.set_ink(self.inks.ink_dict(ink_id) or {"name": ink_id})
            if hasattr(st, "ink_name"):
                st.ink_name.setText(ink_id)
                st.ink_name.setReadOnly(True)
            if getattr(self, "_ink_note", None) is not None and self.inks.is_builtin(ink_id):
                self._ink_note.setText(f"{ink_id}: a built-in ink, read only — values typed here are for this "
                                       "session only.")
            elif getattr(self, "_ink_note", None) is not None:
                miss = self.inks.missing(ink_id)
                self._ink_note.setText(f"{ink_id}: its row of your ink table (Presets & inks › Inks; never inks.csv)."
                                       + (f" [MISSING]: {', '.join(miss)} — the areal loading waits for them."
                                          if miss else ""))
        else:
            if hasattr(st, "ink_name"):
                st.ink_name.setReadOnly(False)
                if self.inks.selected is None and st.ink_name.text() in self._g4_known_inks():
                    st.set_ink(None)
            if getattr(self, "_ink_note", None) is not None:
                self._ink_note.setText("Kept for this session only. The areal loading uses these two values and never "
                                       "a typical one.")
        self.ink_btn.setText(ink_id or NO_INK)
        self.ink_btn.setToolTip((f"Ink {ink_id}" + (" — values missing: " + ", ".join(self.inks.missing(ink_id))
                                                     if self.inks.missing(ink_id) else "") if ink_id else
                                 "No ink picked — click to pick one from your ink table")
                                + " · used by the Electrode card and the print record")
        self._g4_fill_ink_combo()

    def _g4_ink_fields_edited(self) -> None:
        """Settings › Ink edited while an ink of the ink table is picked → its values in its row."""
        st = self.settings
        name = st.ink_name.text().strip() if hasattr(st, "ink_name") else ""
        if getattr(self, "_g4_syncing", False):
            return
        if name != (self._g4_ink or ""):
            self._g4_syncing = True
            try:
                if name and name in self._g4_known_inks():
                    stored = {k: v for k, v in self.inks.values(name).items() if v is not None}
                    if stored:
                        self.select_ink(name)
                    else:
                        self._g4_ink = name
                        self.inks.select(name)
                        st.library_ink = name
                        st.ink_name.setReadOnly(True)
                        self.ink_btn.setText(name)
                        self._g4_fill_ink_combo()
                elif self._g4_ink:
                    self._g4_ink = None
                    self.inks.select(None)
                    st.library_ink = None
                    st.ink_name.setReadOnly(False)
                    self.ink_btn.setText(NO_INK)
                    self._g4_fill_ink_combo()
            finally:
                self._g4_syncing = False
            return
        ink_id = self._g4_ink
        if not ink_id or self.inks.is_builtin(ink_id):       # a built-in ink is read only: session values
            return
        flds = getattr(self.settings, "_ink_fields", {})
        if not flds or not all(f.isValid() for f in flds.values()):
            return
        vals = {k: (None if f.value() is None else float(f.value())) for k, f in flds.items()}
        if vals != self.inks.values(ink_id):
            from .presets_page import PresetError
            try:
                self.inks.set_values(ink_id, vals)
            except PresetError as e:
                self.toast("warn", str(e))
                return
            if getattr(self, "_ink_note", None) is not None:
                miss = self.inks.missing(ink_id)
                self._ink_note.setText(f"{ink_id}: saved in its row of your ink table (never inks.csv)."
                                       + (f" [MISSING]: {', '.join(miss)}." if miss else ""))

    def current_ink_id(self) -> Optional[str]:
        return self._g4_ink

    # ---- export hooks, the report, records
    def _g4_sheet_shown(self, sheet) -> None:
        from .calib_page import CalibImagesSheet
        from .export import ExportSheet
        if isinstance(sheet, ExportSheet):
            def info(s=sheet) -> tuple:
                ps = next((p for p in self._plans.values() if p is not None and p.plan is s.plan), None)
                o = (ps.optimized or {}) if ps is not None else {}
                return ({"ink_id": self._g4_ink} if self._g4_ink else {},
                        f"optimized design {o.get('label') or o.get('name')}" if o else "")
            sheet.record_info = info
            if not getattr(sheet, "_g4_wired", False):
                sheet._g4_wired = True
                sheet.exported.connect(lambda lsp, files, s=sheet: self._g4_exported(s, lsp, files))
                sheet.logRequested.connect(lambda rec: self.open_log(rec or None))
                sheet.reportRequested.connect(lambda lsp, files, s=sheet: self._g4_export_report(s, lsp, files))
        elif isinstance(sheet, CalibImagesSheet) and not getattr(sheet, "_g4_wired", False):
            sheet._g4_wired = True
            sheet.fitDone.connect(self._g4_photo_fitted)

    def _g4_exported(self, sheet, lsp: str, files: list) -> None:
        ps = next((p for p in self._plans.values() if p is not None and p.plan is sheet.plan), None)
        key = ps.key if ps is not None else id(sheet.plan)
        self._g4_exports[key] = {"lsp": lsp, "files": list(files), "pending": str(sheet.pending_path or "")}

    def _g4_report_input(self, ps, files=(), pending=None):
        from .electrode_card import compute, ink_key
        from .report import ReportInput
        ink = self.settings.ink()
        m = ps.electrode.get(ink_key(ink)) if ps.electrode else None
        if m is None:
            m = compute(ps.plan, ps.plan.profile, ink)
            ps.electrode[ink_key(ink)] = m
        sh = self._export_sheets.get(ps.kind)
        bands = None
        if sh is not None and getattr(sh, "bands_ok", False) and sh.plan is ps.plan and sh.n_bands.isValid():
            n, sp, dr, zr, _dxf = sh.band_inputs()
            bands = (n, sp, dr, zr)
        o = ps.optimized or None
        mesh = ps.mesh
        if o and o.get("candidate") is not None and getattr(o["candidate"], "mesh", None) is not None:
            mesh = o["candidate"].mesh
        src = (self.model.disp if (ps.kind == "stl" and self.model is not None) else "")
        return ReportInput(plan=ps.plan, summary=ps.summary or {}, statuses=list(ps.statuses or []),
                           ranges=list(ps.ranges or []), lean=list(ps.lean or []), kind=ps.kind, mesh=mesh,
                           optimized=o, electrode=m, ink=ink, files=[Path(f) for f in files], bands=bands,
                           pending=Path(pending) if pending else None, source=src)

    def write_report(self, path: Path, ps=None, *, files=(), pending=None, background: bool = True) -> Any:
        """The PDF print report of `ps` (default: on screen) at `path`: pictures in a worker, the PDF here."""
        from .report import view_pngs, write_report
        ps = ps or self.ps
        if ps is None:
            return None
        ex = self._g4_exports.get(ps.key) or {}
        inp = self._g4_report_input(ps, files or ex.get("files") or (), pending or ex.get("pending") or None)

        def done(imgs, path=Path(path), inp=inp) -> Any:
            try:
                r = write_report(path, inp, images=imgs)
            except Exception as exc:
                log.exception("report")
                self.toast("fail", f"The report could not be written: {exc}")
                return None
            self.toast("ok", f"Wrote {r.path.name} ({r.pages} page{'s' if r.pages != 1 else ''})", folder=r.path)
            self._g4_last_report = r
            return r
        if not background:
            return done(view_pngs(inp))
        self.bg.submit("report", view_pngs, inp, on_done=done,
                       on_error=lambda e: self.toast("fail", f"The report could not be drawn: {e}"))
        return None

    def open_report(self) -> Any:
        from .report import report_name
        ps = self.ps
        if ps is None:
            self.toast("info", "Slice or generate a design first — then Report… writes its PDF.")
            return None
        p = self.dialogs.save_path("Save the print report", str(Path(self._start_dir("export")) /
                                                                 report_name(ps.plan)), "PDF (*.pdf)")
        if not p:
            return None
        self.prefs.set_last_dir("export", Path(p).parent)
        return self.write_report(Path(p), ps)

    def _g4_export_report(self, sheet, lsp: str, files: list) -> None:
        from .report import report_name
        ps = next((p for p in self._plans.values() if p is not None and p.plan is sheet.plan), self.ps)
        if ps is None:
            return
        self.write_report(Path(lsp).with_name(report_name(ps.plan)), ps, files=files,
                          pending=str(sheet.pending_path or "") or None)

    def _g4_records_sheet(self):
        from .records_page import RecordsSheet
        if self._records_sheet is None:
            self._records_sheet = RecordsSheet(
                self.centralWidget(), registry=lambda: self.records_settings.folder() if self.records_settings else None,
                ink_ids=self._g4_record_ink_ids, current_ink=lambda: self._g4_ink,
                open_path=lambda *a: self.dialogs.open_path(*a),
                open_paths=lambda *a: (self.dialogs.open_paths(*a) if hasattr(self.dialogs, "open_paths") else []),
                pick_folder=lambda t, start="": self.dialogs.folder(t, start or self._start_dir("export")),
                save_path=lambda t, name, f: self.dialogs.save_path(t, str(Path(self._start_dir("export")) / name), f),
                reveal=lambda p: self.dialogs.reveal(p), toast=self.toast,
                calib_folder=lambda: (str(Path(getattr(self._calib_sheet, "written", {})["csv"]).parent)
                                      if getattr(getattr(self, "_calib_sheet", None), "written", None) else None),
                set_registry=self._g4_choose_registry,
                runs=dict(prefs=self.prefs, bg=self.bg, inks=lambda: self.inks.all_ids(), presets=H.nozzle_options,
                          current_preset=lambda: self.settings.nozzle(),
                          fit_table_source=lambda: self.presets.merged_table_file(),
                          save_fit=lambda entry, base, family, source: self._g4_save_fit(
                              entry, base, family=family, origin="print runs fit", source=source)))
            self._records_sheet.logged.connect(lambda _pid: self.records_settings.refresh()
                                               if self.records_settings else None)
        self._records_sheet._sync_registry()                       # noqa: SLF001
        return self._records_sheet

    def open_log(self, record: Optional[str] = None) -> Any:
        """Log this print…: the form with the pending record of the given file, else of the design on screen."""
        sh = self._g4_records_sheet()
        rec = record
        if not rec and self.ps is not None:
            rec = (self._g4_exports.get(self.ps.key) or {}).get("pending") or None
        if rec and Path(rec).is_file():
            sh.load_record(rec)
        sh.tabs.setCurrentIndex(0)
        sh.open_sheet()
        return sh

    def open_prints(self) -> Any:
        sh = self._g4_records_sheet()
        sh.tabs.setCurrentIndex(1)
        sh.refresh_prints()
        sh.open_sheet()
        return sh

    def open_runs(self) -> Any:
        """Print records › Runs: a run record per print, a preset fitted across runs."""
        sh = self._g4_records_sheet()
        sh.tabs.setCurrentWidget(sh.runs)
        sh.runs.sync_folder()
        sh.open_sheet()
        return sh

    # ---- help
    def open_help(self, key: str = "quick-start") -> Any:
        from .help import HelpViewer
        if self._help is None:
            self._help = HelpViewer(self)
        self._help.show()
        self._help.raise_()
        self._help.activateWindow()
        self._help.open_at(key)
        return self._help

    def help_context(self) -> str:
        """The guide section for what is on screen: the open sheet, else the panel with the focus, else the source."""
        from .help import section_for_sheet
        from .sheets import Sheet
        for ch in reversed(self.centralWidget().children()):
            if isinstance(ch, Sheet) and ch.isVisible():
                sec = section_for_sheet(ch)
                if sec:
                    return sec
        fw = QApplication.focusWidget()
        if fw is None or fw.window() is not self:
            fw = self.focusWidget()
        if fw is not None:
            if self.settings.isAncestorOf(fw):
                return "profile"
            if self.library.isAncestorOf(fw):
                return "library"
            if self.inspector.isAncestorOf(fw):
                if self.struct_card.isAncestorOf(fw):
                    return "lattice" if self.struct_card.current_kind() == "lattice" else (
                        "coupons" if self.struct_card.current_kind() in ("coupon", "joint") else "parametric")
                if self.model_card.isAncestorOf(fw):
                    return "profile"
        ws_watch = getattr(self.ws, "_print", False) or getattr(self.ws, "_pplaying", False)
        if ws_watch:
            return "watch"
        if self.source == "lib":
            return "library"
        if self.source == "param":
            kind = self.struct_card.current_kind() if hasattr(self.struct_card, "current_kind") else ""
            return "lattice" if kind == "lattice" else ("coupons" if kind in ("coupon", "joint") else "parametric")
        if self.ps is not None and self.ps.kind == "stl" and self.ps.optimized:
            return "optimize"
        return "quick-start"
