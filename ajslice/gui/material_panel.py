"""
ajslice.gui.material_panel — the Materials panel and the window's material map (Tartnik 1.9, row C4).

The window keeps one `material_map.MaterialMap` with its model: saved in the project, restored with it, each edit one
undo step.  Its bodies are found in the background when a model is shown (the multi-material body sort-out, on the
model as it is on screen: `model_source.model_file` → `material_map.detect_bodies`), so their numbers are the command
line's.  A click in the model view selects a body: the click becomes a ray from the view's camera, cast against the
model's triangles in Python (`pick`), so it needs no GL context.  The selected body is drawn in the highlight colour,
the bodies of a group in the group's colour (while *Colour the model by material* is on).

The panel, under the Size step in the inspector: the selected body (picked in the view, or chosen in the list), its
label, its group and the group's ink and colour, the default ink, the Z bands, which way the map prints (by body or by
height) and a button to the multi-material sheet, which reads the map instead of asking again.  It shows only its
title and a Show button until the map holds something the user set, was made for another model or way up, or a body
is selected (the default inspector stays critical-only).
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout,
                               QWidget)

from ..material_map import COLOURS, MapError, MaterialMap, facts_from_bodies
from . import tokens as T
from .widgets import Button, Card, NumberField, SegmentedControl, WrapLabel, label

log = logging.getLogger("ajslice.gui")

SP = T.SPACE
NO_GROUP = "(no group)"
NEW_GROUP = "New group…"
DEFAULT_INK = "(default ink)"
NO_INK = "(none)"


def ink_choices() -> list[tuple[str, str]]:
    """(preset id, its line) for every ink the multi-material tool can slice: the presets of the table (the built-in
    ink records are one per preset)."""
    try:
        from ..services import multimat as MM_SVC
        return [(p["id"], f"{p['label']} — {MM_SVC.preset_values_text(p)}") for p in MM_SVC.available_presets()]
    except Exception:
        return []


def _swatch_style(colour: str) -> str:
    return (f"QPushButton {{ background: {colour}; border: 1px solid rgba(127,127,127,0.6); border-radius: 4px; "
            "min-width: 22px; max-width: 22px; min-height: 18px; max-height: 18px; }")


# --------------------------------------------------------------------------- #
# the panel
# --------------------------------------------------------------------------- #
class MaterialPanel(Card):
    """The Materials panel (`win`: the window's `MaterialMixin`)."""

    def __init__(self, win: Any, parent: Optional[QWidget] = None) -> None:
        super().__init__("Materials", parent=parent)
        self.win = win
        self._sync = False
        # 1.9: folded to its title by default, so the default inspector stays critical-only; it opens by itself
        # when the map holds something the user set, was made for another model or way up, or a body is selected,
        # and with the button beside the title (`is_open`)
        self._open: Optional[bool] = None               # the user's choice with the button; None: by itself
        self._auto = False
        self.fold_btn = Button("Show", "ghost", tooltip="Show the material map: bodies, groups, inks and height bands")
        self.fold_btn.clicked.connect(self._toggle)
        self.add_head_widget(self.fold_btn)
        self.content = QWidget(self)
        inner = QVBoxLayout(self.content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(SP["sm"])
        self.body.addWidget(self.content)
        self.body = inner                               # (everything below goes into the part that folds)
        self.status = WrapLabel("", "caption", parent=self)
        self.body.addWidget(self.status)
        self.new_map_btn = Button("Start a new map", "secondary", icon_name="rotate-ccw",
                                  tooltip="Keep nothing of the map made for the other model or way up")
        self.new_map_btn.clicked.connect(lambda: self.win.material_new_map())
        self.new_map_btn.hide()
        self.body.addWidget(self.new_map_btn)

        g = QGridLayout()
        g.setHorizontalSpacing(SP["sm"])
        g.setVerticalSpacing(SP["xs"])
        self.body_combo = QComboBox(self)
        self.body_combo.setToolTip("The selected body — click a body in the model view, or choose it here")
        self.body_combo.currentIndexChanged.connect(self._body_chosen)
        self.label_edit = QLineEdit(self)
        self.label_edit.setPlaceholderText("Label, e.g. left wing")
        self.label_edit.setToolTip("A name for the selected body, kept in the project")
        self.label_edit.editingFinished.connect(self._label_done)
        self.group_combo = QComboBox(self)
        self.group_combo.setToolTip("The group the selected body prints with; New group… makes one")
        self.group_combo.activated.connect(self._group_chosen)
        self.group_name = QLineEdit(self)
        self.group_name.setToolTip("The group's name")
        self.group_name.editingFinished.connect(self._group_renamed)
        self.ink_combo = QComboBox(self)
        self.ink_combo.setToolTip("The ink of the selected body's group: every body in the group prints with it")
        self.ink_combo.activated.connect(self._ink_chosen)
        self.colour_btn = QPushButton("", self)
        self.colour_btn.setToolTip("The group's colour in the views (click for the next colour)")
        self.colour_btn.clicked.connect(self._next_colour)
        self.default_combo = QComboBox(self)
        self.default_combo.setToolTip("The ink of every body in no group")
        self.default_combo.activated.connect(self._default_chosen)
        rows = (("Body", self.body_combo), ("Label", self.label_edit), ("Group", self.group_combo),
                ("Group name", self.group_name))
        for r, (text, w) in enumerate(rows):
            g.addWidget(label(text, "muted"), r, 0)
            g.addWidget(w, r, 1, 1, 2)
        g.addWidget(label("Group ink", "muted"), 4, 0)
        g.addWidget(self.ink_combo, 4, 1)
        g.addWidget(self.colour_btn, 4, 2)
        g.addWidget(label("Default ink", "muted"), 5, 0)
        g.addWidget(self.default_combo, 5, 1, 1, 2)
        g.setColumnStretch(1, 1)
        self.body.addLayout(g)
        self.group_line = WrapLabel("", "caption", parent=self)
        self.body.addWidget(self.group_line)

        # Z bands: split by height
        zg = QGridLayout()
        zg.setHorizontalSpacing(SP["sm"])
        zg.setVerticalSpacing(SP["xs"])
        self.split_field = NumberField(minimum=0.001, maximum=1e7, step=10.0, decimals=3, optional=True,
                                       placeholder="height", unit="µm", parent=self)
        self.split_field.setToolTip("A height above the plate where the ink changes")
        self.split_ink = QComboBox(self)
        self.split_ink.setToolTip("The ink above the split")
        self.split_btn = Button("Split", "secondary", tooltip="Split the band at this height; above it, this ink")
        self.split_btn.clicked.connect(self._split)
        zg.addWidget(label("Split at", "muted"), 0, 0)
        zg.addWidget(self.split_field, 0, 1, 1, 2)
        zg.addWidget(label("Ink above", "muted"), 1, 0)
        zg.addWidget(self.split_ink, 1, 1)
        zg.addWidget(self.split_btn, 1, 2)
        zg.setColumnStretch(1, 1)
        self.body.addLayout(zg)
        self.bands_line = WrapLabel("", "caption", parent=self)
        self.body.addWidget(self.bands_line)
        self.clear_bands_btn = Button("Clear the bands", "ghost", tooltip="No split by height")
        self.clear_bands_btn.clicked.connect(lambda: self.win.material_edit("Clear the Z bands",
                                                                            lambda m: m.set_z_bands([])))
        self.body.addWidget(self.clear_bands_btn)

        mrow = QHBoxLayout()
        mrow.setSpacing(SP["xs"])
        mrow.addWidget(label("Print", "muted"))
        self.method = SegmentedControl([("body", "By body", "box", "Each group's ink on its bodies"),
                                        ("height", "By height", "layers", "Each band's ink on its heights")],
                                       current="body")
        self.method.changed.connect(self._method_chosen)
        mrow.addWidget(self.method)
        mrow.addStretch(1)
        self.body.addLayout(mrow)
        self.show_chk = QCheckBox("Colour the model by material", self)
        self.show_chk.setToolTip("The model view shows each group in its colour and the selected body highlighted "
                                 "(off: the faces too flat to print)")
        self.show_chk.toggled.connect(lambda on: self.win.material_show(on))
        self.body.addWidget(self.show_chk)
        brow = QHBoxLayout()
        brow.addStretch(1)
        self.slice_btn = Button("Slice inks…", "primary", icon_name="layers",
                                tooltip="Open the multi-material sheet with the inks of this map")
        self.slice_btn.clicked.connect(lambda: self.win.open_multi())
        brow.addWidget(self.slice_btn)
        self.body.addLayout(brow)
        self.refresh()

    # ------------------------------------------------------------------ show the map
    def _fill_inks(self, combo: QComboBox, first: Optional[str], current: Optional[str]) -> None:
        combo.blockSignals(True)
        combo.clear()
        if first is not None:
            combo.addItem(first, "")
        for pid, tip in ink_choices():
            combo.addItem(pid, pid)
            combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        if current and combo.findData(current) < 0:
            combo.addItem(current, current)
        i = combo.findData(current or "")
        combo.setCurrentIndex(max(0, i))
        combo.blockSignals(False)

    def refresh(self) -> None:
        """Everything from the window's map, its bodies and the selection."""
        w = self.win
        mm: MaterialMap = w.material_map
        sel = w.material_selected()
        self._sync = True
        try:
            st, stale = w.material_status()
            self.status.setText(st)
            self.new_map_btn.setVisible(stale)
            offered = mm.offered() if not stale else []
            self.body_combo.blockSignals(True)
            self.body_combo.clear()
            self.body_combo.addItem("(none selected)", 0)
            for n in offered:
                b = mm.bodies[n]
                self.body_combo.addItem(f"{n} · {b.label}" if b.label else f"Body {n}", n)
            self.body_combo.setCurrentIndex(max(0, self.body_combo.findData(sel or 0)))
            self.body_combo.blockSignals(False)
            has = sel is not None and sel in mm.bodies
            grp = mm.group_of(sel) if has else None
            self.label_edit.setText(mm.bodies[sel].label if has else "")
            self.group_combo.clear()
            self.group_combo.addItem(NO_GROUP, "")
            for name in mm.group_names():
                self.group_combo.addItem(name, name)
            self.group_combo.addItem(NEW_GROUP, "\x00new")
            self.group_combo.setCurrentIndex(max(0, self.group_combo.findData(grp.name if grp else "")))
            self.group_name.setText(grp.name if grp else "")
            self._fill_inks(self.ink_combo, DEFAULT_INK, grp.ink if grp else None)
            self.colour_btn.setStyleSheet(_swatch_style(grp.colour if grp else COLOURS[-1]))
            self._fill_inks(self.default_combo, NO_INK, mm.default_ink)
            self._fill_inks(self.split_ink, None, None)
            for wd in (self.label_edit, self.group_combo):
                wd.setEnabled(has)
            for wd in (self.group_name, self.ink_combo, self.colour_btn):
                wd.setEnabled(grp is not None)
            if has:
                ink = mm.ink_of_body(sel)
                where = (f"in group {grp.name} ({len(grp.bodies)} bod{'y' if len(grp.bodies) == 1 else 'ies'})"
                         if grp else "in no group")
                self.group_line.setText(f"{mm.label_of(sel)} is {where}: it prints with "
                                        + (f"{ink}." if ink else "no ink yet — choose a group ink or a default ink."))
            else:
                lines = [t for _c, t in mm.legend()]
                self.group_line.setText("; ".join(lines) if lines else "No groups yet: select a body, then New group….")
            bands = mm.bands_z()
            self.refresh_bands()
            self.method.set_current(mm.method or ("height" if bands and not mm.body_inks() else "body"))
            self.show_chk.blockSignals(True)
            self.show_chk.setChecked(bool(w.material_showing()))
            self.show_chk.blockSignals(False)
            self.show_chk.setEnabled(bool(offered))
            self._auto = bool(stale or has or not mm.is_empty())
        finally:
            self._sync = False
        self._show_fold()

    # ------------------------------------------------------------------ folded / open
    def is_open(self) -> bool:
        """Open when the user opened it with the button; else when the map holds something the user set, was made
        for another model or way up, or a body is selected."""
        return self._open if self._open is not None else self._auto

    def _toggle(self) -> None:
        self._open = not self.is_open()
        self._show_fold()

    def _show_fold(self) -> None:
        on = self.is_open()
        self.content.setVisible(on)
        self.fold_btn.setText("Hide" if on else "Show")
        self.fold_btn.setToolTip(("Fold the material map" if on else
                                  "Show the material map: bodies, groups, inks and height bands")
                                 + (f" — {self.status.text()}" if self.status.text() else ""))

    def refresh_bands(self) -> None:
        """The Z bands' line: each band's heights and ink and — 1.9, one store with the layer slider's Split here —
        the layers it takes on the plan on screen (the slider's bands), as the command line rounds them."""
        mm: MaterialMap = self.win.material_map
        bands = mm.bands_z()
        fn = getattr(self.win, "material_band_layers", None)
        layers = fn() if callable(fn) else None

        def one(i: int, z0: float, z1: float, ink: str) -> str:
            t = f"{z0:g} µm–top {ink}" if z1 == float("inf") else f"{z0:g}–{z1:g} µm {ink}"
            if layers is not None and i < len(layers):
                t += f" (layers {layers[i][0]:,}–{layers[i][1]:,})" if layers[i] else " (no layer)"
            return t
        self.bands_line.setText("By height: " + "; ".join(one(i, z0, z1, ink) for i, (z0, z1, ink, _c)
                                                           in enumerate(bands)) if bands else
                                "No split by height (the whole height prints by body).")
        self.bands_line.setToolTip("The same bands as Split here on the layer slider: the layers are the plan's on "
                                   "screen" if layers is not None else "")
        self.clear_bands_btn.setVisible(bool(bands))

    # ------------------------------------------------------------------ edits (each one undo step)
    def _body_chosen(self, _i: int) -> None:
        if self._sync:
            return
        n = self.body_combo.currentData()
        self.win.material_select(int(n) or None)

    def _label_done(self) -> None:
        sel = self.win.material_selected()
        if self._sync or sel is None:
            return
        text = self.label_edit.text().strip()
        if text == self.win.material_map.bodies[sel].label:
            return
        self.win.material_edit(f"Body {sel} label: {text or 'none'}", lambda m: m.set_label(sel, text))

    def _group_chosen(self, _i: int) -> None:
        sel = self.win.material_selected()
        if self._sync or sel is None:
            return
        data = self.group_combo.currentData()
        if data == "\x00new":
            def fn(m: MaterialMap) -> None:
                g = m.add_group()
                m.assign(sel, g.name)
            self.win.material_edit(f"Body {sel} into a new group", fn)
            return
        name = data or None
        cur = self.win.material_map.group_of(sel)
        if (cur.name if cur else None) == name:
            return
        self.win.material_edit(f"Body {sel} → {name or 'no group'}", lambda m: m.assign(sel, name))

    def _group_renamed(self) -> None:
        sel = self.win.material_selected()
        grp = self.win.material_map.group_of(sel) if sel is not None else None
        new = self.group_name.text().strip()
        if self._sync or grp is None or not new or new == grp.name:
            return
        old = grp.name
        self.win.material_edit(f"Group {old} → {new}", lambda m: m.rename_group(old, new))

    def _ink_chosen(self, _i: int) -> None:
        sel = self.win.material_selected()
        grp = self.win.material_map.group_of(sel) if sel is not None else None
        if self._sync or grp is None:
            return
        ink = self.ink_combo.currentData() or None
        if ink == grp.ink:
            return
        name = grp.name
        self.win.material_edit(f"Group {name} ink: {ink or 'default'}", lambda m: m.set_group_ink(name, ink))

    def _next_colour(self) -> None:
        sel = self.win.material_selected()
        grp = self.win.material_map.group_of(sel) if sel is not None else None
        if grp is None:
            return
        i = COLOURS.index(grp.colour) if grp.colour in COLOURS else -1
        col = COLOURS[(i + 1) % len(COLOURS)]
        name = grp.name
        self.win.material_edit(f"Group {name} colour", lambda m: m.set_group_colour(name, col))

    def _default_chosen(self, _i: int) -> None:
        if self._sync:
            return
        ink = self.default_combo.currentData() or None
        if ink == self.win.material_map.default_ink:
            return
        self.win.material_edit(f"Default ink: {ink or 'none'}", lambda m: m.set_default_ink(ink))

    def _split(self) -> None:
        z = self.split_field.value()
        ink = self.split_ink.currentData() or None
        if z is None or not ink:
            self.win.toast("warn", "Give the height of the split and the ink above it.")
            return
        self.win.material_edit(f"Split at {z:g} µm: {ink} above", lambda m: (m.split_at(float(z), ink),
                                                                               m.set_method("height")))

    def _method_chosen(self, key: str) -> None:
        if self._sync or key == self.win.material_map.method:
            return
        self.win.material_edit("Print by body" if key == "body" else "Print by height", lambda m: m.set_method(key))


# --------------------------------------------------------------------------- #
# the window's part
# --------------------------------------------------------------------------- #
class MaterialMixin:
    """The window's material map, its bodies, the selection and the Materials panel (`MainWindow` mixes it in)."""

    def _c4_init(self) -> None:
        self.material_map = MaterialMap()
        self._c4_bodies: Optional[dict] = None        # {"sha", "picker", "bodies", "face_body", "facts"}
        self._c4_pending: Optional[str] = None        # the model hash whose bodies are being found
        self._c4_selected: Optional[int] = None
        self._c4_show = False
        self._c4_last_show: Optional[tuple] = None    # the last (model, mask, scale) shown in the model view
        self.material_panel = MaterialPanel(self)
        self.material_panel.hide()
        lay = self.inspector.top
        lay.insertWidget(lay.indexOf(self.inspector.setup_stack) + 1, self.material_panel)
        undo = getattr(self, "undo", None)
        if undo is not None:
            undo.material_apply = self._c4_apply_state
        sig = getattr(self.ws, "modelClicked", None)
        if sig is not None:
            sig.connect(self.material_pick_at)

    # ------------------------------------------------------------------ state
    def material_selected(self) -> Optional[int]:
        return self._c4_selected

    def material_showing(self) -> bool:
        return bool(self._c4_show)

    def material_bodies_ready(self) -> bool:
        m = getattr(self, "model", None)
        return m is not None and self._c4_bodies is not None and self._c4_bodies["sha"] == m.sha

    def material_status(self) -> tuple[str, bool]:
        """(the panel's first line, whether the map was made for another model or way up)."""
        m = getattr(self, "model", None)
        mm = self.material_map
        if m is None:
            return "Open a model to give its parts inks.", False
        if not self.material_bodies_ready():
            return "Finding the bodies (parts separated by gaps)…", False
        if not mm.matches(m.sha):
            return ("This map was made for another model or for this one another way up: its groups are not used "
                    "here."), True
        n, e = len(mm.offered()), len(mm.empty_shells())
        tail = f" ({e} empty shell{'' if e == 1 else 's'} left out)" if e else ""
        if n <= 1:
            return f"One body{tail}: it prints with one ink, or split it by height below.", False
        return f"{n} bodies{tail}. Click a body in the model view, or choose it here.", False

    # ------------------------------------------------------------------ edits
    def material_edit(self, text: str, fn: Callable[[MaterialMap], Any]) -> bool:
        """Apply `fn` to the map as ONE undo step named `text`; a refused edit says why and changes nothing."""
        before = self.material_map.to_dict()
        work = self.material_map.copy()
        try:
            fn(work)
        except MapError as exc:
            self.toast("warn", str(exc))
            self.material_panel.refresh()
            return False
        after = work.to_dict()
        if after == before:
            return False
        self._c4_set_map(work)
        undo = getattr(self, "undo", None)
        if undo is not None and hasattr(undo, "push_material"):
            undo.push_material(text, before, after)
        self._c4_changed()
        return True

    def _c4_set_map(self, new: MaterialMap) -> None:
        """The window's map becomes `new` — the same object keeps it (a view holding the map reads the new one)."""
        self.material_map.__dict__.update(new.__dict__)

    def _c4_apply_state(self, state: dict) -> None:
        """Undo / redo: the map as it was."""
        self._c4_set_map(MaterialMap.from_dict(state))
        if self._c4_selected is not None and self._c4_selected not in self.material_map.bodies:
            self._c4_selected = None
        self._c4_changed()

    def _c4_changed(self) -> None:
        self.material_panel.refresh()
        self._c4_redraw()

    def material_new_map(self) -> None:
        """A new map for the model on screen (one undo step)."""
        m = getattr(self, "model", None)
        facts = self._c4_bodies["facts"] if self.material_bodies_ready() else []

        def fn(mm: MaterialMap) -> None:
            fresh = MaterialMap()
            fresh.set_bodies(facts, m.sha if m is not None else None)
            mm.__dict__.update(fresh.__dict__)
        self.material_edit("New material map", fn)

    # ------------------------------------------------------------------ the model and its bodies
    def material_model_changed(self, new_document: bool) -> None:
        """A model was installed: a new document (Open, a drop, Recent, New) starts an empty map; a project's model
        keeps the project's map.  The bodies are found for whatever model is shown (`_c4_shown`)."""
        if new_document:
            self._c4_set_map(MaterialMap())
            self._c4_selected = None
            self._c4_show = False
            self.material_panel._open = None           # (folded again until the new map holds something)
        self.material_panel.setVisible(getattr(self, "model", None) is not None)
        self.material_panel.refresh()

    def material_restore(self, d: Optional[dict]) -> None:
        """The project's map (none: an empty one); a map this version cannot read is set aside with a word."""
        try:
            self._c4_set_map(MaterialMap.from_dict(d))
        except MapError as exc:
            self._c4_set_map(MaterialMap())
            self.toast("warn", f"The project's material map was not read: {exc}")
        self._c4_selected = None
        self._c4_show = bool(self.material_map.groups)
        self.material_panel.refresh()

    def material_capture(self) -> Optional[dict]:
        """The map for the project (None when the user set nothing in it)."""
        mm = self.material_map
        return None if mm.is_empty() else mm.to_dict()

    def _c4_shown(self, m: Any, mask: Any, scale: float) -> None:
        """The window shows model `m` (`_ws_show_model`): its bodies are found once per model (by its hash)."""
        self._c4_last_show = (m, mask, scale)
        self.material_panel.setVisible(m is not None and self._view == "stl")
        if m is None or self.material_bodies_ready() or self._c4_pending == m.sha:
            return
        self._c4_pending = m.sha
        self.material_panel.refresh()
        sha = m.sha
        self.bg.submit_job("materials", find_bodies, m,
                           on_done=lambda res, sha=sha: self._c4_found(res, sha),
                           on_error=lambda exc, sha=sha: self._c4_failed(exc, sha))

    def _c4_found(self, res: dict, sha: str) -> None:
        if self._c4_pending == sha:
            self._c4_pending = None
        m = getattr(self, "model", None)
        if m is None or m.sha != sha:
            return
        self._c4_bodies = res
        if self.material_map.matches(sha) or self.material_map.is_empty():
            self.material_map.set_bodies(res["facts"], sha)       # not an edit: the model's own parts (a map with
            #                                                       nothing set follows the model, turned too)
        if self._c4_selected is not None and self._c4_selected not in self.material_map.offered():
            self._c4_selected = None
        self.material_panel.refresh()
        self._c4_redraw()

    def _c4_failed(self, exc: BaseException, sha: str) -> None:
        if self._c4_pending == sha:
            self._c4_pending = None
        from .tasks import JobCancelled
        if isinstance(exc, JobCancelled):
            return
        log.warning("material map: the bodies were not found: %s", exc)
        self.material_panel.status.setText(f"The bodies could not be found: {exc}")

    # ------------------------------------------------------------------ selection and picking
    def material_select(self, n: Optional[int]) -> None:
        """Select body `n` (None: none); turns the material colours on the first time."""
        mm = self.material_map
        if n is not None and (n not in mm.offered() or not mm.matches(getattr(self.model, "sha", None))):
            n = None
        self._c4_selected = n
        if n is not None and not self._c4_show:
            self._c4_show = True
        if n is not None:                              # (a body picked: the panel opens to show it)
            self.material_panel._open = None
        self.material_panel.refresh()
        self._c4_redraw()

    def material_pick_at(self, sx: float, sy: float, camera: dict) -> Optional[int]:
        """A click in the model view at (sx, sy) with the view's camera (`pick.view_camera`): the body under it is
        selected (a click on nothing clears the selection).  Returns the body's number."""
        n = self.material_pick(camera, sx, sy)
        self.material_select(n)
        return n

    def material_pick(self, camera: dict, sx: float, sy: float) -> Optional[int]:
        """The body under pixel (sx, sy) of the model view (None: a miss, or the bodies are not found yet)."""
        from . import pick as P
        md = getattr(self.ws, "md", None)
        m = getattr(self, "model", None)
        if md is None or m is None or not self.material_bodies_ready():
            return None
        o, d = P.camera_ray(camera, sx, sy)
        picker = self._c4_bodies["picker"]
        shift = P.mesh_shift(m.mesh, picker.prepared)
        o_mm = P.display_to_mesh(o, md.offset_um, md.scale) + shift
        return picker.pick(o_mm, d)

    def material_show(self, on: bool) -> None:
        self._c4_show = bool(on)
        self._c4_redraw()
        self.material_panel.refresh()

    # ------------------------------------------------------------------ the model view's colours
    def material_face_rgba(self, m: Any) -> Optional[tuple]:
        """(per-face RGBA of the mesh on screen, legend) — the groups' colours, the selected body highlighted; None
        when the colours are off or the bodies are not found yet."""
        if not self._c4_show or m is None or not self.material_bodies_ready() or \
                not self.material_map.matches(m.sha):
            return None
        mm = self.material_map
        from .viewdata import view_colors
        c = view_colors(self.theme)
        fb = self._c4_bodies["face_body"]
        if len(fb) != len(m.mesh.faces):
            return None
        base = np.array(T.rgbaf(c["mesh"], 1.0), dtype=np.float32)
        fc = np.repeat(base[None, :], len(fb), axis=0)
        legend = []
        for n in mm.offered():
            col = mm.colour_of_body(n)
            if col:
                fc[fb == n] = T.rgbaf(col, 1.0)
        for col, text in mm.legend():
            legend.append(("square", col, text))
        sel = self._c4_selected
        if sel is not None:
            hi = c["measure"]
            fc[fb == sel] = T.rgbaf(hi, 1.0)
            legend.insert(0, ("square", hi, f"selected: {mm.label_of(sel)}"))
        if not legend:
            legend = [("square", c["mesh"], "no group yet")]
        return fc, legend

    def _c4_redraw(self) -> None:
        last = self._c4_last_show
        m = getattr(self, "model", None)
        if last is None or m is None or last[0] is not m or self._view != "stl":
            return
        if getattr(self, "_ws_has_plan", False) and not self._c4_show:
            return                                   # a plan on screen: the model view is redrawn when shown
        self._ws_show_model(m, last[1], last[2])


def find_bodies(model: Any, cancel_token: Any = None) -> dict:
    """Background: the bodies of the model as it is on screen, as the command line numbers them (the file the
    multi-material sheet reads: `model_source.model_file`), and the body of each face on screen."""
    from ..material_map import detect_bodies
    from .model_source import model_file
    from .pick import BodyPicker
    folder = Path(tempfile.mkdtemp(prefix="ajslice_mm_bodies_"))
    try:
        mf = model_file(model, folder)
        if cancel_token is not None:
            cancel_token.check()
        (prepared, _note), bodies = detect_bodies(mf.path)
        if cancel_token is not None:
            cancel_token.check()
        picker = BodyPicker(prepared, bodies)
        face_body = picker.face_bodies(model.mesh)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return {"sha": model.sha, "picker": picker, "bodies": bodies, "face_body": face_body,
            "facts": facts_from_bodies(bodies)}


__all__ = ["MaterialPanel", "MaterialMixin", "find_bodies", "ink_choices"]
