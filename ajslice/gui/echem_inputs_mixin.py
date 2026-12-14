"""1.9 (E5, E5b): the main window's side of the Echem tab's inputs — its edits as undo steps and project state, and
the ink (whose record names the material) fed to the tab.  Moved here unchanged so `window.py` stays under its line
budget; it uses the window's `ws`, `settings`, `undo`, `inks` and `_g4_ink`."""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger("ajslice.gui")


class EchemInputsMixin:
    def _echem_page_made(self):
        return getattr(self.ws, "_echem", None)

    def _echem_hook(self) -> None:
        """The Echem tab's page, once made: its edits become undo steps and project state, and it follows the ink
        (its record names the material whose parameter set the battery check takes)."""
        page = self._echem_page_made()
        if page is None or getattr(page, "_e5_hooked", False) or not hasattr(page, "settingsEdited"):
            return
        page._e5_hooked = True
        page.settingsEdited.connect(self._echem_edited)
        if getattr(self, "undo", None) is not None:
            self.undo.echem_apply = self._echem_apply
        if getattr(self, "_echem_state", None) is not None:
            page.apply_echem_state(self._echem_state)
        if hasattr(page, "viewEdited"):                 # 1.9: the map's view is kept with the project
            page.viewEdited.connect(self._echem_view_edited)
            if getattr(self, "_echem_view", None) is not None:
                page.apply_view_state(self._echem_view)
        self._echem_feed_ink()

    def _echem_feed_ink(self) -> None:
        """Settings › Ink and the picked ink record → the Echem tab (`EchemPage.set_ink`)."""
        page = self._echem_page_made()
        if page is None or not hasattr(page, "set_ink"):
            return
        ink = self.settings.ink()
        texts: list = []
        try:
            from ..battery.chemistry import texts_of_record
            ink_id = getattr(self, "_g4_ink", None) or ink.get("name")
            lib = getattr(self, "inks", None)
            rec = lib.record(ink_id) if (lib is not None and ink_id) else None
            if rec is not None:
                from ..inks import preset_entry
                entry = preset_entry(rec.preset) if rec.preset else None
                texts = texts_of_record(rec, str((entry or {}).get("label") or ""))
        except Exception:                               # noqa: BLE001 - the tab then reads the preset's label only
            log.debug("echem ink record", exc_info=True)
        page.set_ink(ink, texts)

    def _echem_edited(self, text: str, before: dict, after: dict) -> None:
        self._echem_state = dict(after)
        if getattr(self, "undo", None) is not None:
            self.undo.push_echem(text, before, after)

    def _echem_apply(self, state: Optional[dict]) -> None:
        """Undo / redo of an Echem edit."""
        self._echem_state = dict(state) if state else None
        page = self._echem_page_made()
        if page is not None:
            page.apply_echem_state(state)

    def echem_capture(self) -> Optional[dict]:
        """The Echem tab's edits for the project (None when they are the defaults)."""
        from .echem_page import EchemPage
        page = self._echem_page_made()
        st = page.echem_state() if page is not None and hasattr(page, "echem_state") else \
            getattr(self, "_echem_state", None)
        return None if not st or st == EchemPage.default_state() else dict(st)

    def _echem_view_edited(self) -> None:
        """1.9: the user moved the map's view — the recovery file follows (a view is not an undo step)."""
        self._g3_recovery_dirty = True

    def echem_view_capture(self) -> Optional[dict]:
        """1.9: the Echem map's view for the project — mode, C-rate, cut axis and position (None: the defaults)."""
        from .echem_page import EchemPage
        page = self._echem_page_made()
        st = page.view_state() if page is not None and hasattr(page, "view_state") else \
            getattr(self, "_echem_view", None)
        return None if not st or st == EchemPage.default_view_state() else dict(st)

    def echem_view_restore(self, d: Optional[dict]) -> None:
        """1.9: a project's Echem map view (None: the defaults); kept for the page when it is not made yet."""
        self._echem_view = dict(d) if d else None
        page = self._echem_page_made()
        if page is not None and hasattr(page, "apply_view_state"):
            page.apply_view_state(d)

    def echem_restore(self, d: Optional[dict]) -> None:
        """A project's Echem edits (None: the defaults)."""
        self._echem_state = dict(d) if d else None
        page = self._echem_page_made()
        if page is not None and hasattr(page, "apply_echem_state"):
            page.apply_echem_state(d)
