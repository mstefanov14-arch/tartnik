"""
ajslice.gui.menu_actions — Batch…, Compare print…, What's new, and the opt-in update check mixin for MainWindow.
"""
from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import QTimer


class V11PMixin:
    """Batch…, What's new, and opt-in update check wiring for MainWindow."""

    def _init_v11_p(self) -> None:
        from .about import AppSettings
        self._batch_sheet = None
        self._whats_new_sheet = None
        self.a_batch = self._act("Batch…", self.open_batch, icon="layers",
                                 tip="Slice or optimize several models with the active profile")
        self.a_whats_new = self._act("What's new", lambda: self.open_whats_new())
        self._compare_sheet = None
        self.a_compare_print = self._act("Compare print…", lambda: self.open_compare_print(), icon="crosshair",
                                         tip="A top view of a print over its design: what printed where")
        m = self.menu
        acts = m.actions()

        def after(anchor, new) -> None:
            i = acts.index(anchor) if anchor in acts else -1
            nxt = acts[i + 1] if 0 <= i < len(acts) - 1 else None
            m.insertAction(nxt, new) if nxt is not None else m.addAction(new)
        after(self.a_calib_images, self.a_batch)
        acts = m.actions()
        after(self.a_batch, self.a_compare_print)          # with Calibrate from images…, after Batch…
        after(self.a_about, self.a_whats_new)
        if hasattr(self, "_fill_tools_menu"):
            self._fill_tools_menu()
        self.app_settings = None
        from . import about as _about
        if hasattr(self.settings, "_body") and _about.UPDATE_CHECK_ENABLED:
            self.app_settings = AppSettings(self.prefs, on_result=self._update_result, parent=self)
            self.app_settings.install(self.settings)
            try:
                folds = json.loads(self.prefs.get("settings/groups", "{}") or "{}")
                if "app" in folds:
                    self.app_settings.section.set_expanded(bool(folds["app"]), emit=False)
            except (ValueError, TypeError):
                pass
        if not self.prefs.temporary:
            QTimer.singleShot(1200, self._v11_p_startup)

    def _v11_p_startup(self) -> None:
        from .. import appinfo as AI
        from .about import K_LAST_SEEN
        if AI.whats_new_due(self.prefs.get(K_LAST_SEEN)):
            self.prefs.set(K_LAST_SEEN, AI.version())
            self.open_whats_new()
        if self.app_settings is not None:
            self.app_settings.auto_check()

    def open_whats_new(self) -> Any:
        from .about import WhatsNewSheet
        if self._whats_new_sheet is None:
            self._whats_new_sheet = WhatsNewSheet(self.centralWidget())
        self._whats_new_sheet.open_sheet()
        return self._whats_new_sheet

    def _update_result(self, info, err: str, manual: bool) -> None:
        """An update check's answer: a toast with the links when a newer version exists."""
        from .about import _open_url, update_toast_text
        if info is not None and info.newer:
            url = info.notes_url or info.download_url
            self.toasts.show_toast("info", update_toast_text(info), timeout_ms=15000,
                                   action=("Release page", lambda: _open_url(url)) if url else None)
        elif manual and info is not None:
            self.toast("ok", info.message())

    def open_compare_print(self) -> Any:
        """Compare print…: a top view of a print over its design — the plan on screen as it is (never sliced again),
        or a .lsp the program wrote."""
        from .calib_page import IMAGE_FILTER
        from .compare_page import DESIGN_FILTER, ComparePrintSheet
        if self._compare_sheet is None:
            def plan():
                ps = getattr(self, "ps", None)
                return getattr(ps, "plan", None) if ps is not None else None
            self._compare_sheet = ComparePrintSheet(
                self.centralWidget(), bg=self.bg, toast=self.toast,
                pick_image=lambda: self.dialogs.open_path("The top view of the print", "", IMAGE_FILTER),
                pick_design=lambda: self.dialogs.open_path("The design that was printed", "", DESIGN_FILTER),
                pick_folder=lambda: self.dialogs.folder("Folder for the results (never the image's folder)", ""),
                ask=getattr(self.dialogs, "ask", None), plan=plan, theme=self.theme)
        self._compare_sheet.open_sheet()
        return self._compare_sheet

    def open_batch(self) -> Any:
        from .batch_dialog import MESH_FILTER, BatchSheet
        if self._batch_sheet is None:
            def prof():
                st = self.settings.state()
                return st.prof if st.valid else None
            self._batch_sheet = BatchSheet(
                self.centralWidget(), profile=prof, confirmed=lambda: bool(self.settings.state().confirmed),
                pick_files=lambda: self.dialogs.open_paths("Models for the batch", str(self._start_dir("stl")),
                                                           MESH_FILTER),
                pick_folder=lambda title: self.dialogs.folder(title, str(self._start_dir("export"))),
                toast=self.toast)
        self._batch_sheet._sync()                # noqa: SLF001 — the profile may have changed since it was built
        self._batch_sheet.open_sheet()
        return self._batch_sheet
