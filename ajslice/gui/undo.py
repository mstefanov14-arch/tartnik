"""
ajslice.gui.undo — undo / redo for the desktop app (v1.1 Phase 3; docs/PLAN_v1.1.md D1).

A command stack over what the user edits:

* the profile and the settings (Settings: preset, the values, "These are my values", passes, rules, ink);
* the size (the model card: height / scale / fit, the name, the surviving fraction);
* the parametric card's values (every kind, the lattice family and its parameters);
* "Use this design" and "Back to the original" (a design comes back from the candidate kept in memory — undo never
  re-runs the optimizer);
* the optimizer sheet's *Same designs on any computer*, its intent and its two removal choices (1.9);
* the material map's edits (1.9: a body's label, its group, a group's ink or colour, the default ink, the Z bands —
  the layer slider's Split here and the multi-material sheet's changes included) — each one step (`push_material`),
  its states the map's own dictionaries;
* the Echem tab's edits (1.9: the C-rates, the wall porosity, the material's parameter set, the battery parameters) —
  each one step (`push_echem`), its states the tab's own (`EchemPage.echem_state`).

Not undoable: Export and library saves (files written) — the Edit menu says so.

How an edit is recorded: the recorder keeps a *baseline* snapshot of the editable state, refreshed at every user input
(a key, a click, the wheel) before the widget handles it.  When a tracked panel says it changed (and an input happened
just before), the difference to the baseline becomes ONE command — a cascade (the card's Layers → Settings › Passes)
is one step.  Changes no input caused (the size suggestion arriving, the profile following the header) only move the
baseline.  Typing in one field coalesces into one step: the same field, the same focus, within `COALESCE_S`.

`UndoStack` and the snapshot helpers' data are Qt-free; the readers / writers of the widgets and `UndoRecorder` use Qt.
"""
from __future__ import annotations

import contextlib
import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

log = logging.getLogger("ajslice.gui")

#: typing in one field within this many seconds of the last keystroke is one step [ASSUMED]
COALESCE_S = 1.5
#: an input this recent makes a tracked change the user's (seconds)
INPUT_WINDOW_S = 1.0
#: the stack keeps this many steps
LIMIT = 200
NOT_UNDOABLE = "Export and library saves: not undoable"     # v1.3: a menu item ≤ 6 words
NOT_UNDOABLE_TIP = "Export and library saves write files — they are not undone."

_ids = itertools.count(1)


# --------------------------------------------------------------------------- #
# the stack (Qt-free)
# --------------------------------------------------------------------------- #
@dataclass
class Command:
    """One step: `before` / `after` states of `kind` ("edit": the editable snapshot; "design": the window's design
    state), the changed `keys`, the label `text` ("Critical angle 40 → 45 °")."""
    text: str
    kind: str
    before: Any
    after: Any
    keys: tuple = ()
    t: float = field(default_factory=time.monotonic)
    focus: int = 0
    typing: bool = False
    id: int = field(default_factory=lambda: next(_ids))


class UndoStack:
    """done / undone lists; `state()` names the current state (the top command's id, 0 = the start) so the project
    can tell "clean" (saved) from "dirty"."""

    def __init__(self, limit: int = LIMIT) -> None:
        self.done: list[Command] = []
        self.undone: list[Command] = []
        self.limit = int(limit)
        self.clean_state: int = 0
        self.listeners: list[Callable[[], None]] = []

    def _changed(self) -> None:
        for fn in list(self.listeners):
            try:
                fn()
            except Exception:
                log.exception("undo listener")

    def state(self) -> int:
        return self.done[-1].id if self.done else 0

    def mark_clean(self) -> None:
        self.clean_state = self.state()
        self._changed()

    def is_clean(self) -> bool:
        return self.state() == self.clean_state

    def push(self, cmd: Command, *, coalesce: bool = True) -> bool:
        """Add `cmd` (the edit already happened); True when it merged into the top step (typing in one field)."""
        top = self.done[-1] if self.done else None
        merged = False
        if (coalesce and top is not None and top.kind == "edit" == cmd.kind and top.typing and cmd.typing
                and top.keys == cmd.keys and top.focus == cmd.focus and cmd.t - top.t <= COALESCE_S
                and top.id != self.clean_state):
            top.after, top.t, top.text = cmd.after, cmd.t, cmd.text_merged if hasattr(cmd, "text_merged") else cmd.text
            merged = True
        else:
            self.done.append(cmd)
            if len(self.done) > self.limit:
                drop = self.done.pop(0)
                if drop.id == self.clean_state:
                    self.clean_state = -1               # the saved state fell off the stack: never clean again
        self.undone.clear()
        self._changed()
        return merged

    def undo(self) -> Optional[Command]:
        if not self.done:
            return None
        c = self.done.pop()
        self.undone.append(c)
        self._changed()
        return c

    def redo(self) -> Optional[Command]:
        if not self.undone:
            return None
        c = self.undone.pop()
        self.done.append(c)
        self._changed()
        return c

    def can_undo(self) -> bool:
        return bool(self.done)

    def can_redo(self) -> bool:
        return bool(self.undone)

    def undo_text(self) -> str:
        return self.done[-1].text if self.done else ""

    def redo_text(self) -> str:
        return self.undone[-1].text if self.undone else ""

    def clear(self) -> None:
        self.done.clear()
        self.undone.clear()
        self.clean_state = 0
        self._changed()


# --------------------------------------------------------------------------- #
# the editable state: readers and writers of the panels
# --------------------------------------------------------------------------- #
def _num(v: Any) -> Any:
    return None if v is None else float(v)


def settings_state(panel: Any) -> dict:
    """Settings as plain data: the preset, every numeric value, the confirmation, passes, workers, rules, ink."""
    if panel is None or getattr(panel, "_error", None):
        return {}
    from .settings import NUM
    return {"nozzle": panel.nozzle(),
            "values": {f: _num(panel._rows[f].field.value()) for f in NUM if f in panel._rows},
            "confirmed": bool(panel.confirm.isChecked()),
            "passes": int(panel.passes.value() or 1),
            "workers": None if panel.workers.value() is None else int(panel.workers.value()),
            "toggles": {k: bool(r.box.isChecked()) for k, r in panel._toggles.items()},
            "segs": {k: str(r.seg.current()) for k, r in panel._segs.items()},
            "ink": dict(panel.ink())}


#: 1.9: the optimizer sheet's choices that projects and undo keep, with the sheet's own defaults — *Same designs on any
#: computer* (off), the intent (Preserve design), *Also offer a trimmed design* (off) and *Allow elements that cannot
#: print to be lost* (on); the names are the run's parameters (`OptimizerSheet.params`)
OPTIMIZER_DEFAULTS = {"work_budget": False, "intent": "preserve", "allow_removal": False, "allow_loss": True}


def optimizer_state(win: Any, full: bool = False) -> dict:
    """The optimizer sheet's saved choices as plain data (1.9) — read from the sheet when it is made, else the values
    the window keeps for it until it is (`OPTIMIZER_DEFAULTS` at first).  *Same designs on any computer* always; the
    intent and the two removal choices only when they differ from their defaults, so a project that keeps the defaults
    reads as before; `full`: every choice (undo's snapshot)."""
    sh = getattr(win, "_opt_sheet", None)
    if sh is not None and getattr(sh, "work_budget", None) is not None:
        cur = {"work_budget": bool(sh.work_budget.isChecked()), "intent": str(sh.intent.current()),
               "allow_removal": bool(sh.allow.isChecked()), "allow_loss": bool(sh.lose.isChecked())}
    else:
        kept = dict(getattr(win, "_opt_choices", None) or {})
        cur = {k: kept.get(k, v) for k, v in OPTIMIZER_DEFAULTS.items()}
        cur["work_budget"] = bool(getattr(win, "_opt_work_budget", False))
    if full:
        return cur
    return {"work_budget": cur["work_budget"],
            **{k: v for k, v in cur.items() if k != "work_budget" and v != OPTIMIZER_DEFAULTS[k]}}


def apply_optimizer_state(win: Any, d: Optional[dict]) -> None:
    """Put `optimizer_state` back: the sheet's controls when it exists (no undo step; the intent's lines follow), and
    the values the window keeps for a sheet made later.  None or {} = the defaults; a choice the state does not name
    takes its default (a project saved before 1.9 named only the first)."""
    d = dict(d or {})
    from ..optimize.contracts import INTENTS
    st = {k: d.get(k, v) for k, v in OPTIMIZER_DEFAULTS.items()}
    st["work_budget"], st["allow_removal"], st["allow_loss"] = (bool(st["work_budget"]), bool(st["allow_removal"]),
                                                                 bool(st["allow_loss"]))
    if st["intent"] not in INTENTS:
        st["intent"] = OPTIMIZER_DEFAULTS["intent"]
    win._opt_work_budget = st["work_budget"]
    win._opt_choices = dict(st)
    sh = getattr(win, "_opt_sheet", None)
    if sh is None or getattr(sh, "work_budget", None) is None:
        return
    for box, on in ((sh.work_budget, st["work_budget"]), (sh.allow, st["allow_removal"]), (sh.lose, st["allow_loss"])):
        if box.isChecked() != on:
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
    if sh.intent.current() != st["intent"]:
        sh.intent.set_current(st["intent"])             # no signal: not an undo step
        sh._intent_changed(st["intent"])                # its line, the trimmed design's line, the found list


def apply_settings_state(panel: Any, d: dict) -> Optional[str]:
    """Put `settings_state` back: the preset first (its values restart from it, as a header pick does), then every
    field without its own signal, then ONE `changed`.  Returns the preset id the state names when this computer has
    no such preset (a user preset another library made): the current preset is kept, with the state's values on it
    (v1.1 follow-up — the caller says so)."""
    if not d or panel is None or getattr(panel, "_error", None):
        return None
    missing = None
    nz = d.get("nozzle")
    if nz is not None and str(nz) != str(panel.nozzle()):
        from ..services import helpers as H
        n = next((o for o in H.nozzle_options() if str(o) == str(nz)), None)
        if n is not None:
            panel._apply_preset(n, emit=False)
        else:
            missing = str(nz)
    from ..model import read_old_names
    for f, v in read_old_names(d.get("values") or {}, "The saved Settings").items():   # an earlier name too
        row = panel._rows.get(f)
        if row is not None:
            row.field.setValue(v)
    if d.get("values") is not None and "growth_margin" not in d["values"] and "growth_margin" in panel._rows:
        panel._rows["growth_margin"].field.setValue(0.0)       # a state saved before the margin existed: none
    for w, v in ((panel.confirm, bool(d.get("confirmed"))),):
        w.blockSignals(True)
        w.setChecked(v)
        w.blockSignals(False)
    panel.passes.setValue(int(d.get("passes") or 1))
    panel.workers.setValue(d.get("workers"))
    for k, on in (d.get("toggles") or {}).items():
        r = panel._toggles.get(k)
        if r is not None:
            r.box.blockSignals(True)
            r.box.setChecked(bool(on))
            r.box.blockSignals(False)
    for k, cur in (d.get("segs") or {}).items():
        r = panel._segs.get(k)
        if r is not None:
            r.seg.set_current(str(cur), emit=False)
    if "ink" in d and dict(d.get("ink") or {}) != dict(panel.ink()):
        panel.set_ink(d.get("ink"))
    panel._emit()
    return missing


#: the size card's fields (attribute names on `stl_panel.ModelSizeCard`)
SIZE_FIELDS = ("height", "scale", "fit_w", "fit_d", "fit_h", "survive")


def size_state(card: Any) -> Optional[dict]:
    """The size card as plain data (None without a model).  Under "the suggestion" the height / scale are the
    suggestion's, so they are not kept (they follow it)."""
    m = getattr(card, "model", None)
    if card is None or m is None:
        return None
    src = str(getattr(card, "size_src", "") or "")
    d = {"sha": getattr(m, "sha", None), "mode": card.mode.current(), "size_src": src,
         "fit_sep": bool(card.fit_sep.isChecked()), "name": card.name.text()}
    for f in SIZE_FIELDS:
        if src == "suggestion" and f in ("height", "scale"):
            continue
        d[f] = _num(getattr(card, f).value())
    return d


def apply_size_state(card: Any, d: Optional[dict]) -> bool:
    """Put `size_state` back (only on the same model); True when applied."""
    m = getattr(card, "model", None)
    if not d or card is None or m is None or d.get("sha") != getattr(m, "sha", None):
        return False
    card._prefill_sha = m.sha                         # the suggestion that arrives later never replaces this size
    for f in SIZE_FIELDS:
        if f in d:
            fld = getattr(card, f)
            fld.blockSignals(True)
            fld.setValue(d[f])
            fld.blockSignals(False)
    card.fit_sep.blockSignals(True)
    card.fit_sep.setChecked(bool(d.get("fit_sep")))
    card.fit_sep.blockSignals(False)
    if card.name.text() != str(d.get("name", card.name.text())):
        card.name.setText(str(d.get("name")))
        card._check_name()
    mode = str(d.get("mode") or "height")
    card.mode.set_current(mode)
    card.stack.setCurrentIndex({"height": 0, "scale": 1, "fit": 2}.get(mode, 0))
    src = str(d.get("size_src") or "")
    if src == "suggestion" and card._sug.get("height_mm"):
        card.apply_suggestion(round(float(card._sug["height_mm"]) * 1000.0, 2))    # emits changed
    else:
        card.size_src = src or card.size_src
        card.changed.emit()
    return True


#: card fields NOT kept: the layer rows mirror Settings › Passes (kept there), the joint page's preset is the header's
CARD_SKIP = {"pad_layers", "pad_height", "wavy_layers", "wavy_height", "jc_preset"}


def _card_fields(card: Any) -> dict:
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit
    from .widgets import NumberField
    out = {}
    for k, w in vars(card).items():
        if k.startswith("_") or k in CARD_SKIP or k == "kind":
            continue
        if isinstance(w, (NumberField, QLineEdit, QCheckBox, QComboBox)) and not _is_name(card, w):
            out[k] = w
    return out


def _is_name(card: Any, w: Any) -> bool:
    return any(w is e for e in getattr(card, "_names", {}).values())


def _read(w: Any) -> Any:
    from PySide6.QtWidgets import QCheckBox, QComboBox
    from .widgets import NumberField
    if isinstance(w, NumberField):
        return _num(w.value())
    if isinstance(w, QCheckBox):
        return bool(w.isChecked())
    if isinstance(w, QComboBox):
        d = w.currentData()
        return d if isinstance(d, (str, int, float, bool)) or d is None else str(d)
    return w.text()


def _write(w: Any, v: Any) -> None:
    from PySide6.QtWidgets import QCheckBox, QComboBox
    from .widgets import NumberField
    w.blockSignals(True)
    try:
        if isinstance(w, NumberField):
            w.setValue(v)
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, QComboBox):
            i = w.findData(v)
            if i < 0:
                i = next((j for j in range(w.count()) if str(w.itemData(j)) == str(v)), -1)
            if i >= 0:
                w.setCurrentIndex(i)
        else:
            w.setText("" if v is None else str(v))
    finally:
        w.blockSignals(False)


def lattice_state(page: Any) -> dict:
    if page is None:
        return {}
    return {"family": page.kind(), "values": {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                                              for k, v in page.values().items()},
            "name": page.name.text() if not page._name_auto else None}


def apply_lattice_state(page: Any, d: dict) -> None:
    if not d or page is None:
        return
    fam = d.get("family")
    if fam and fam != page.kind():
        page.family.blockSignals(True)
        page.set_family(fam)
        page.family.blockSignals(False)
        page.stack.setCurrentIndex(max(0, page.family.currentIndex()))
    form = page.form()
    for n, v in (d.get("values") or {}).items():
        f = form.fields.get(n)
        if f is not None:
            _write(f, v)
    for dep, sw in __import__("ajslice.gui.lattice_page", fromlist=["DEPENDS"]).DEPENDS.items():
        if dep in form.rows and sw in form.fields:
            form.rows[dep].setVisible(bool(form.fields[sw].isChecked()))
    nm = d.get("name")
    page._name_auto = not nm
    if nm:
        page.name.setText(str(nm))
    page.generated = None
    page.refresh()


def card_state(card: Any) -> dict:
    """The parametric card as plain data: the kind, every field of every kind (by attribute name), the typed names
    (an automatic name follows the values and is not kept) and the lattice."""
    if card is None:
        return {}
    return {"kind": card.current_kind(),
            "fields": {k: _read(w) for k, w in _card_fields(card).items()},
            "names": {k: e.text() for k, e in card._names.items() if not card._name_auto.get(k, True)},
            "lattice": lattice_state(getattr(card, "lattice", None))}


def apply_card_state(card: Any, d: dict) -> None:
    if not d or card is None:
        return
    fields = _card_fields(card)
    for k, v in (d.get("fields") or {}).items():
        w = fields.get(k)
        if w is not None:
            _write(w, v)
    names = d.get("names") or {}
    for k, e in card._names.items():
        if k in names:
            e.setText(str(names[k]))
            card._name_auto[k] = False
            card._check_name(k)
        else:
            card._name_auto[k] = True
    apply_lattice_state(getattr(card, "lattice", None), d.get("lattice") or {})
    kind = d.get("kind")
    if kind and kind != card.current_kind():
        card.kind.set_current(kind)
        card._kind_picked(kind)                       # the page, the title, the estimates
    card._edited()                                    # the automatic names, the estimate, ONE `changed`


# --------------------------------------------------------------------------- #
# labels ("Undo Critical angle 40 → 45 °")
# --------------------------------------------------------------------------- #
def flat(d: Any, prefix: str = "") -> dict:
    """{"settings.values.critical_angle_deg": 40.0, …} (dicts flattened; lists kept as values)."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(flat(v, key))
                if not v:
                    out[key] = {}
            else:
                out[key] = v
    elif prefix:
        out[prefix] = d
    return out


def diff_keys(a: dict, b: dict) -> tuple:
    fa, fb = flat(a), flat(b)
    return tuple(sorted(k for k in set(fa) | set(fb) if fa.get(k, "∅") != fb.get(k, "∅")))


def _fmt(v: Any) -> str:
    if v is None:
        return "blank"
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def key_label(key: str, win: Any = None) -> str:
    parts = key.split(".")
    dom = parts[0]
    try:
        if dom == "settings":
            from .settings import NUM, TOGGLES
            if parts[1] == "values":
                return NUM.get(parts[2], (None, parts[2]))[1]
            if parts[1] == "toggles":
                return TOGGLES.get(parts[2], (None, parts[2]))[1]
            return {"nozzle": "Preset", "confirmed": "These are my values", "passes": "Passes",
                    "workers": "Worker processes", "ink": "Ink", "segs": {"print_order": "Print order",
                                                                          "edge": "Fill edges"}.get(
                        parts[2] if len(parts) > 2 else "", "Rules")}.get(parts[1], "Settings")
        if dom == "size":
            return {"name": "Name", "survive": "Surviving area fraction", "fit_sep": "Fit in a box"}.get(
                parts[1], "Size")
        if dom == "card":
            if parts[1] == "kind":
                return "Structure kind"
            if parts[1] == "names":
                return "Name"
            if parts[1] == "lattice":
                if len(parts) > 3 and parts[2] == "values" and win is not None:
                    page = win.struct_card.lattice
                    p = page.form().params.get(parts[3]) if hasattr(page.form(), "params") else None
                    return f"Lattice {str((p or {}).get('label', parts[3])).lower()}"
                return "Lattice family" if parts[2:3] == ["family"] else "Lattice"
            if parts[1] == "fields" and win is not None:
                w = getattr(win.struct_card, parts[2], None)
                row = w.parent() if w is not None else None
                txt = getattr(getattr(row, "label", None), "text", lambda: "")()
                from PySide6.QtWidgets import QCheckBox
                if not txt and isinstance(w, QCheckBox):       # 1.9: a check box is named by its own text
                    txt = w.text()
                return txt or parts[2]
        if dom == "design_dirty":
            return "Design"
        if dom == "optimizer":
            from .optimizer import LOSS_LABEL, TRIM_LABEL, WORK_BUDGET_TEXT
            return {"work_budget": WORK_BUDGET_TEXT, "intent": "Optimizer intent", "allow_removal": TRIM_LABEL,
                    "allow_loss": LOSS_LABEL}.get(parts[1] if len(parts) > 1 else "", "Optimizer")
    except Exception:
        pass
    return key


def label_for(keys: tuple, before: dict, after: dict, win: Any = None) -> str:
    """The step's name: one value with its change ("Critical angle 40 → 45"), else the group ("Preset", "Size",
    "Ink"), else the first one + how many more."""
    keys = tuple(k for k in keys if not k.startswith("design_dirty"))
    if not keys:
        return "Edit"
    if any(k == "settings.nozzle" for k in keys):
        fb, fa = flat(before), flat(after)
        return f"Preset {_fmt(fb.get('settings.nozzle'))} → {_fmt(fa.get('settings.nozzle'))}"
    labels = list(dict.fromkeys(key_label(k, win) for k in keys))
    if len(keys) == 1:
        fb, fa = flat(before), flat(after)
        a, b = fb.get(keys[0]), fa.get(keys[0])
        if isinstance(a, (int, float, type(None))) and isinstance(b, (int, float, type(None))) and \
                not isinstance(a, bool) and not isinstance(b, bool):
            return f"{labels[0]} {_fmt(a)} → {_fmt(b)}"
        if isinstance(b, bool):
            return f"{labels[0]} {_fmt(b)}"
        return labels[0]
    if len(labels) == 1:
        return labels[0]
    if all(k.startswith("size.") for k in keys):
        return "Size"
    return f"{labels[0]} + {len(labels) - 1} more"


# --------------------------------------------------------------------------- #
# the recorder (Qt)
# --------------------------------------------------------------------------- #
def _make_recorder_class():
    from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
    from PySide6.QtWidgets import QApplication, QLineEdit

    INPUT = {QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel}

    class UndoRecorder(QObject):
        """Watches the window's editable panels and records each user edit as one step; applies undo / redo."""

        stackChanged = Signal()
        pushed = Signal(str, bool)                # (text, merged)
        applied = Signal(str, str)                # ("undo" | "redo", text)

        def __init__(self, win: Any) -> None:
            super().__init__(win)
            self.win = win
            self.stack = UndoStack()
            self.stack.listeners.append(self.stackChanged.emit)
            self._suspend = 0
            self._base: Optional[dict] = None
            self._last_input = 0.0
            self._focus = 0
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.setInterval(0)
            self._timer.timeout.connect(self._record)
            self.design_apply: Optional[Callable[[Any], None]] = None
            self.material_apply: Optional[Callable[[Any], None]] = None    # 1.9 (C4): puts a material map back
            self.echem_apply: Optional[Callable[[Any], None]] = None       # 1.9 (E5): puts the Echem tab's edits back
            sigs = [win.settings.changed, win.settings.inkChanged, win.model_card.changed,
                    win.model_card.surviveChanged, win.struct_card.changed]
            lat = getattr(win.struct_card, "lattice", None)
            if lat is not None:
                sigs.append(lat.changed)
            for s in sigs:
                s.connect(self._touched)
            QApplication.instance().installEventFilter(self)
            self._base = self.snapshot()

        # ---------------------------------------------------------------- state
        def snapshot(self) -> dict:
            w = self.win
            ps = w._plans.get("stl") if hasattr(w, "_plans") else None
            opt = (ps.optimized or {}) if ps is not None else {}
            return {"settings": settings_state(w.settings), "size": size_state(w.model_card) if w.model is not None
                    else None, "card": card_state(w.struct_card),
                    "design_dirty": bool(opt.get("dirty")) if opt else None,
                    "optimizer": optimizer_state(w, full=True)}

        @contextlib.contextmanager
        def suspended(self):
            self._suspend += 1
            try:
                yield
            finally:
                self._suspend -= 1
                if not self._suspend:
                    self._timer.stop()
                    self._base = self.snapshot()

        def rebase(self) -> None:
            """The current state is the new baseline (a model opened, a project loaded)."""
            self._timer.stop()
            self._base = self.snapshot()

        # ---------------------------------------------------------------- input → baseline
        def eventFilter(self, obj, ev) -> bool:                    # noqa: N802 (Qt name)
            try:
                return self._filter(obj, ev)
            except Exception:                       # an event filter never raises into Qt
                log.debug("undo event filter", exc_info=True)
                return False

        def _filter(self, obj, ev) -> bool:
            t = ev.type()
            if t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and isinstance(obj, QLineEdit) \
                    and self._ours(obj):
                how = self._undo_key(ev)
                if how:
                    if t == QEvent.Type.ShortcutOverride:
                        ev.ignore()                 # the window's Undo / Redo action, never the field's text undo
                        return True
                    ev.accept()                     # the action did not take it (an inactive window): do it here
                    (self.win.do_undo if how == "undo" else self.win.do_redo)()
                    return True
            if t in INPUT and not self._suspend:
                if not self._timer.isActive():
                    self._base = self.snapshot()
                    fw = QApplication.focusWidget()
                    self._focus = id(fw) if fw is not None else 0
                    self._typing = isinstance(fw, QLineEdit) and t == QEvent.Type.KeyPress
                self._last_input = time.monotonic()
            return False

        @staticmethod
        def _undo_key(ev) -> str:
            mods = ev.modifiers()
            ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            if not ctrl:
                return ""
            if ev.key() == Qt.Key.Key_Y or (ev.key() == Qt.Key.Key_Z and shift):
                return "redo"
            if ev.key() == Qt.Key.Key_Z:
                return "undo"
            return ""

        def _ours(self, obj) -> bool:
            try:
                return self.win.isAncestorOf(obj)
            except Exception:
                return False

        def _touched(self, *_a) -> None:
            if self._suspend:
                return
            self._timer.start()

        def _record(self) -> None:
            if self._suspend:
                return
            now = self.snapshot()
            base = self._base
            self._base = now
            if base is None or time.monotonic() - self._last_input > INPUT_WINDOW_S:
                return                              # not the user's edit (a suggestion, the header's profile …)
            keys = diff_keys(base, now)
            keys = tuple(k for k in keys if not k.startswith("design_dirty"))
            if not keys:
                return
            cmd = Command(text=label_for(keys, base, now, self.win), kind="edit", before=base, after=now, keys=keys,
                          focus=self._focus, typing=bool(getattr(self, "_typing", False)))
            top = self.stack.done[-1] if self.stack.done else None
            if top is not None and top.kind == "edit" and top.keys == keys:
                cmd.text_merged = label_for(keys, top.before, now, self.win)    # type: ignore[attr-defined]
            merged = self.stack.push(cmd)
            self.pushed.emit(self.stack.undo_text(), merged)

        # ---------------------------------------------------------------- design steps
        def push_design(self, text: str, before: Any, after: Any) -> None:
            self._timer.stop()
            self.stack.push(Command(text=text, kind="design", before=before, after=after), coalesce=False)
            self._base = self.snapshot()
            self.pushed.emit(text, False)

        def push_material(self, text: str, before: Any, after: Any) -> None:
            """1.9 (C4): one step of the material map (`before` / `after`: its `to_dict()`); nothing when equal."""
            if before == after:
                return
            self._timer.stop()
            self.stack.push(Command(text=text, kind="material", before=before, after=after), coalesce=False)
            self._base = self.snapshot()
            self.pushed.emit(text, False)

        def push_echem(self, text: str, before: Any, after: Any) -> None:
            """1.9 (E5): one step of the Echem tab (`before` / `after`: its `echem_state()`); nothing when equal."""
            if before == after or self._suspend:
                return
            self._timer.stop()
            self.stack.push(Command(text=text, kind="echem", before=before, after=after), coalesce=False)
            self._base = self.snapshot()
            self.pushed.emit(text, False)

        # ---------------------------------------------------------------- undo / redo
        def undo(self) -> Optional[str]:
            self._flush()
            c = self.stack.undo()
            if c is None:
                return None
            self._apply(c, c.before)
            self.applied.emit("undo", c.text)
            return c.text

        def redo(self) -> Optional[str]:
            self._flush()
            c = self.stack.redo()
            if c is None:
                return None
            self._apply(c, c.after)
            self.applied.emit("redo", c.text)
            return c.text

        def _flush(self) -> None:
            if self._timer.isActive():              # an edit made just now is a step before it is undone
                self._timer.stop()
                self._record()

        def _apply(self, c: Command, state: Any) -> None:
            with self.suspended():
                if c.kind == "design":
                    if callable(self.design_apply):
                        self.design_apply(state)
                    return
                if c.kind == "material":
                    if callable(self.material_apply):
                        self.material_apply(state)
                    return
                if c.kind == "echem":
                    if callable(self.echem_apply):
                        self.echem_apply(state)
                    return
                self.apply_snapshot(state)

        def apply_snapshot(self, snap: dict) -> None:
            w = self.win
            cur = self.snapshot()
            if snap.get("settings") != cur.get("settings"):
                apply_settings_state(w.settings, snap.get("settings") or {})
            if snap.get("card") != cur.get("card"):
                apply_card_state(w.struct_card, snap.get("card") or {})
            if snap.get("size") and snap.get("size") != cur.get("size"):
                apply_size_state(w.model_card, snap.get("size"))
            if "optimizer" in snap and snap.get("optimizer") != cur.get("optimizer"):
                apply_optimizer_state(w, snap.get("optimizer"))     # 1.9: the optimizer sheet's saved choices
            dd = snap.get("design_dirty")
            ps = w._plans.get("stl") if hasattr(w, "_plans") else None
            if dd is not None and ps is not None and ps.optimized is not None:
                ps.optimized["dirty"] = bool(dd)    # undoing the edit that made the design "changed" un-marks it
                if hasattr(w, "_update_stale"):
                    w._update_stale()

    return UndoRecorder


_RECORDER_CLS = None


def UndoRecorder(win: Any):                           # noqa: N802 — a class factory (Qt imported lazily)
    global _RECORDER_CLS
    if _RECORDER_CLS is None:
        _RECORDER_CLS = _make_recorder_class()
    return _RECORDER_CLS(win)


__all__ = ["UndoStack", "Command", "UndoRecorder", "settings_state", "apply_settings_state", "optimizer_state",
           "apply_optimizer_state", "OPTIMIZER_DEFAULTS", "size_state",
           "apply_size_state", "card_state", "apply_card_state", "lattice_state", "apply_lattice_state", "diff_keys",
           "label_for", "COALESCE_S", "NOT_UNDOABLE", "NOT_UNDOABLE_TIP"]
