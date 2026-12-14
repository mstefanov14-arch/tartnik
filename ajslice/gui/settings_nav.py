"""
ajslice.gui.settings_nav — the Settings navigator: every setting of the app in one place.

Opened by the logo or the wordmark in the header, by *Settings…* in the menu and by Ctrl+,.  A sheet with a section
list on the left (Process and inks · Slice · Optimizer · Views · Files · Records · About), the section's settings on
the right, and a search field that finds a setting in any section.  The panels, toolbars and sheets where each setting
lives stay as they are.

**One source of truth.**  Every control here is bound to the control where the setting lives (the Settings panel, the
header and the menu, the views' toolbar, the optimizer sheet, the library and the records): it shows that control's
value and writes through that control's own path, so a change in either place shows in both, and a change made here is
saved in projects and undone exactly like the same change made there.  The navigator keeps no value of its own.

**The index.**  `INDEX` lists every setting of the app, by where it lives (`Entry.key`, "<place>.<name>"); `bind`
turns an entry into a `Binding` on a window (None when this build or this window has no such control).  The tests
check the index against the window's own widgets: every input of the Settings panel, every checkable menu choice,
every toggle of the views' toolbar and every option of the optimizer sheet is an entry here.

Not settings, and so not here (`NOT_SETTINGS`): the ruler (a momentary tool), *Watch it print* (playback), the camera
buttons and the view mode (moving around), the folders a file dialog remembers, and the inputs of one design or one job
(the size step, the shape cards, the optimizer's target size, the export and batch choices).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem,
                               QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from . import tokens as T
from .sheets import Sheet
from .widgets import Button, NumberField, ParamRow, SearchField, SegmentedControl, label, overline

SP = T.SPACE

#: (id, title) of the sections, in the list's order
SECTIONS = (("process", "Process and inks"), ("slice", "Slice"), ("optimizer", "Optimizer"), ("views", "Views"),
            ("files", "Files"), ("records", "Records"), ("about", "About"))
#: one caption line at the top of each section (what it holds and where else it lives)
SECTION_LINES = {
    "process": "The preset, process and ink values of the Settings panel: a change here shows there too.",
    "slice": "The slice rules of the Settings panel: a change here shows there too.",
    "optimizer": "The options of Optimize for AJ…: a change here shows on its sheet too.",
    "views": "The window's choices from the menu, and the options of the views' toolbars.",
    "files": "Where the library is kept, and the lists of recent files and projects.",
    "records": "Where print records and run records are kept.",
    "about": "This build of Tartnik, its user guide and its keyboard shortcuts.",
}
#: the Optimizer section before the optimizer sheet exists (its options live on that sheet)
OPT_NOT_OPEN = "Optimize for AJ… holds these options once it has opened for a slice: its defaults, for now."


@dataclass(frozen=True)
class Entry:
    """One setting: where it lives (`key`), the section and group it is listed under, its label ("" = the label it has
    where it lives), and for the two options that leave material out of a print, the line and picture said in place."""
    key: str
    section: str
    group: str
    label: str = ""
    note: str = ""
    picture: str = ""
    action: bool = False           # a button (opens a sheet, clears a list), not a value


def _thin_line() -> str:
    from .settings import THIN_LINE
    return THIN_LINE


def _trim_line() -> str:
    from .optimizer import TRIM_LINE
    return TRIM_LINE


def _lose_line() -> str:
    from .optimizer import LOSS_LINE
    return LOSS_LINE


def _note_line(note: str) -> str:
    """The line said in place under an option that leaves something out (its `Entry.note`)."""
    return {"thin": _thin_line, "lose": _lose_line}.get(note, _trim_line)()


#: every setting of the app (and the buttons that open where the rest of a setting is edited), in display order
INDEX: tuple[Entry, ...] = (
    # ---- Process and inks (Settings panel)
    Entry("panel.nozzle", "process", "Machine & nozzle", "Preset"),
    Entry("action.a_presets", "process", "Machine & nozzle", "Presets & inks…", action=True),
    Entry("panel.num.arc_diameter_um", "process", "Process"),
    Entry("panel.num.layer_height_um", "process", "Process"),
    Entry("panel.num.critical_angle_deg", "process", "Process"),
    Entry("panel.confirm", "process", "Process", "These are my values"),
    Entry("panel.num.min_trace_um", "process", "More process values"),
    Entry("panel.num.clearance_um", "process", "More process values"),
    Entry("panel.num.scan_speed_mm_s", "process", "More process values"),
    Entry("panel.num.shutter_cycle_s", "process", "More process values"),
    Entry("panel.num.focus_ratio", "process", "More process values"),
    Entry("panel.num.growth_margin", "process", "More process values"),
    Entry("panel.passes", "process", "More process values", "Passes"),
    Entry("win.ink", "process", "Ink (electrode metrics)", "Ink (your ink table)"),
    Entry("panel.ink.dried_density_g_cm3", "process", "Ink (electrode metrics)", "Dried density"),
    Entry("panel.ink.solids_fraction", "process", "Ink (electrode metrics)", "Solids fraction"),
    Entry("panel.ink.active_fraction", "process", "Ink (electrode metrics)", "Active fraction"),
    Entry("panel.ink_name", "process", "Ink (electrode metrics)", "Ink name"),
    Entry("panel.num.pillar_max_diam_um", "process", "Advanced"),
    Entry("panel.num.leaning_clearance_um", "process", "Advanced"),
    Entry("panel.num.line_width_um", "process", "Advanced"),
    Entry("panel.workers", "process", "Advanced", "Worker processes"),
    # ---- Slice (Settings panel › Rules & paths)
    Entry("panel.toggle.square_fillets", "slice", "Rules & paths"),
    Entry("panel.toggle.outline_only", "slice", "Rules & paths"),
    Entry("panel.toggle.thin_widen", "slice", "Rules & paths", note="thin", picture="thin"),
    Entry("panel.toggle.growth_match", "slice", "Rules & paths"),
    Entry("panel.toggle.short_strokes", "slice", "Rules & paths"),
    Entry("panel.seg.edge", "slice", "Rules & paths"),
    Entry("panel.seg.print_order", "slice", "Print order"),
    Entry("panel.toggle.alternate_starts", "slice", "Print order"),
    Entry("panel.toggle.lead_in", "slice", "Print order"),
    Entry("panel.toggle.cal_box", "slice", "Added to the print"),
    Entry("panel.toggle.reference_set", "slice", "Added to the print"),
    # ---- Optimizer (the optimizer sheet)
    Entry("opt.intent", "optimizer", "Intent", "Intent"),
    Entry("opt.lose", "optimizer", "Removal", note="lose", picture="lose"),
    Entry("opt.trim", "optimizer", "Removal", note="trim", picture="trim"),
    Entry("opt.infill.cell", "optimizer", "Lattice infill", "Lattice infill"),
    Entry("opt.infill.density", "optimizer", "Lattice infill", "Density"),
    Entry("opt.infill.skin", "optimizer", "Lattice infill", "Skin lines"),
    Entry("action.a_optimize", "optimizer", "Open", "Optimize for AJ…", action=True),
    # ---- Views (the menu, the views' toolbars, Settings panel › Ink › Show Echem tab)
    Entry("action.a_theme", "views", "Window"),
    Entry("action.a_detail", "views", "Window"),
    Entry("action.a_left", "views", "Window"),
    Entry("action.a_right", "views", "Window"),
    Entry("ws.opt.below", "views", "Layer 2D overlays", "Layer below (dashed)"),
    Entry("ws.opt.removed", "views", "Layer 2D overlays", "Removed contours"),
    Entry("ws.opt.bead", "views", "Layer 2D overlays", "Bead width"),
    Entry("ws.opt.order", "views", "Layer 2D overlays", "Print order"),
    Entry("ws.opt.cursor", "views", "Layer 2D overlays", "Cursor read-out"),
    Entry("ws.ghost", "views", "Build-up 3D", "Ghost of the model"),
    Entry("ws.solid", "views", "Build-up 3D", "Layers below: solid or lines"),
    Entry("ws.zscale", "views", "Build-up 3D", "Z display scale"),
    Entry("ws.legend", "views", "Every view", "Legend"),
    Entry("panel.echem_tab", "views", "Every view", "Show Echem tab"),
    # ---- Files
    Entry("files.library", "files", "Library", "Library folder"),
    Entry("action.a_proj_embed", "files", "Projects"),
    Entry("files.recent_projects", "files", "Projects", "Clear recent projects", action=True),
    Entry("action.a_clear_recent", "files", "Models", "Clear recent files", action=True),
    # ---- Records
    Entry("records.registry", "records", "Print records", "Registry folder"),
    Entry("action.a_prints", "records", "Print records", "Prints…", action=True),
    Entry("records.runs", "records", "Run records", "Run records folder"),
    Entry("action.a_runs", "records", "Run records", "Print runs…", action=True),
    # ---- About
    Entry("about.version", "about", "This build", "Version"),
    Entry("about.update", "about", "This build", "Check for updates"),
    Entry("action.a_about", "about", "This build", "About Tartnik", action=True),
    Entry("action.a_whats_new", "about", "This build", "What's new", action=True),
    Entry("action.a_help", "about", "Help", "User guide", action=True),
    Entry("action.a_keys", "about", "Help", "Keyboard shortcuts", action=True),
)
#: what the app has that is NOT a setting (and why) — the tests use it to tell a forgotten setting from these
NOT_SETTINGS = {
    "ws.opt.ruler": "a momentary tool (off again when the window opens)",
    "ws.print": "Watch it print: playback, not a setting",
    "ws.camera": "the camera buttons move the view",
    "ws.mode": "the view mode is where you look, not a setting",
    "action.a_cancel": "cancels a running job",
}


def entry(key: str) -> Optional[Entry]:
    return next((e for e in INDEX if e.key == key), None)


# --------------------------------------------------------------------------- #
# bindings: an entry on a window
# --------------------------------------------------------------------------- #
@dataclass
class Binding:
    """How the navigator reads and writes one setting where it lives.  `target` is the control (or object) that holds
    the value; `signals` are the ones that say it changed (the navigator refreshes on them)."""
    kind: str                                         # number | toggle | segs | combo | text | folder | action | info
    label: str
    help: str = ""
    where: str = ""
    target: Any = None
    get: Callable[[], Any] = lambda: None
    set: Callable[[Any], None] = lambda _v: None
    items: list = field(default_factory=list)         # segs: [(key, text, icon, tip)], combo: [(data, text, tip)]
    items_fn: Optional[Callable[[], list]] = None     # combo items read again on every refresh (the ink table)
    number: dict = field(default_factory=dict)        # NumberField keyword arguments (number), or {"min", "max"} (spin)
    enabled: Callable[[], bool] = lambda: True
    why_disabled: str = ""
    reset: Optional[Callable[[], None]] = None
    changed: Optional[Callable[[], bool]] = None      # "changed from the preset" (number rows of the panel)
    tags: Optional[Callable[[], tuple]] = None        # (tags, source tooltip) — the provenance pill
    placeholder: Callable[[], str] = lambda: ""
    read_only: Callable[[], bool] = lambda: False
    signals: list = field(default_factory=list)


def _number_spec(fld: NumberField) -> dict:
    return dict(minimum=fld._min, maximum=fld._max, step=fld._step, decimals=fld._dec, integer=fld._int,
                optional=fld._opt, unit=fld._unit.text())


def _action_text(a) -> str:
    return a.text().replace("&&", "\x00").replace("&", "").replace("\x00", "&")


def bind(win: Any, e: Entry) -> Optional[Binding]:
    """The `Binding` of `e` on `win`, or None when this window has no such control (a part of the app this build or
    this window does not have: an update check that is off, a stand-in workspace in a test)."""
    try:
        return _bind(win, e)
    except (AttributeError, KeyError, TypeError):
        return None


def _bind(win: Any, e: Entry) -> Optional[Binding]:
    from . import settings as ST
    panel = win.settings
    place, _, name = e.key.partition(".")
    if place == "panel":
        if getattr(panel, "_error", None):
            return None
        sigs = [panel.changed]
        if name == "nozzle":
            combo = panel.preset_combo
            items = [(combo.itemData(i), combo.itemText(i), str(combo.itemData(i, Qt.ItemDataRole.ToolTipRole) or ""))
                     for i in range(combo.count())]
            return Binding("combo", e.label, ST.HELP["nozzle"], "Settings panel › Machine & nozzle", combo,
                           get=panel.nozzle, set=panel.set_nozzle, items=items, signals=sigs + [panel.presetChanged])
        if name.startswith("num."):
            f = name[4:]
            row = panel.rows()[f]

            def tags(f=f):
                from . import adapters as A
                prof = panel.state().prof
                return (A.field_tags(prof, f), A.prov_source(prof, f)) if prof is not None else ((), "")
            return Binding("number", e.label or ST.NUM[f][1], ST.HELP.get(f, ""), _panel_where(panel, f), row.field,
                           get=row.field.value, set=lambda v, f=f: panel.set_field(f, v),
                           number=_number_spec(row.field), reset=lambda f=f: panel.reset_field(f),
                           changed=lambda f=f: panel.field_changed(f), tags=tags,
                           placeholder=row.field.placeholderText, signals=sigs)
        if name in ("passes", "workers"):
            fld = panel.passes if name == "passes" else panel.workers
            return Binding("number", e.label, ST.HELP[name], _panel_where(panel, name), fld, get=fld.value,
                           set=lambda v, n=name: panel.set_field(n, v), number=_number_spec(fld),
                           reset=lambda n=name: panel.reset_field(n), changed=lambda n=name: panel.field_changed(n),
                           placeholder=fld.placeholderText, signals=sigs)
        if name == "confirm":
            box = panel.confirm
            return Binding("toggle", e.label or box.text(), ST.HELP["confirm"], "Settings panel › Process", box,
                           get=box.isChecked, set=box.setChecked, signals=sigs)
        if name.startswith("toggle."):
            k = name[7:]
            row = panel.toggles()[k]
            return Binding("toggle", e.label or ST.TOGGLES[k][1], ST.HELP.get(k, ""), "Settings panel › Rules & paths",
                           row.box, get=row.box.isChecked, set=row.box.setChecked, signals=sigs)
        if name.startswith("seg."):
            k = name[4:]
            row = panel.segs()[k]
            items = {"print_order": ST.ORDER_ITEMS, "edge": ST.EDGE_ITEMS}[k]
            return Binding("segs", e.label or row.label.text(), ST.HELP.get(k, ""), "Settings panel › Rules & paths",
                           row.seg, get=row.seg.current, set=lambda v, s=row.seg: s.set_current(v, emit=True),
                           items=list(items), signals=sigs)
        if name.startswith("ink."):
            k = name[4:]
            fld = panel._ink_fields[k]                                  # noqa: SLF001 — the panel's own fields

            def set_ink(v, fld=fld):
                fld.setValue(v)
                panel.inkChanged.emit()                                 # as the field's own edit does
            return Binding("number", e.label, fld.toolTip(), "Settings panel › Ink", fld, get=fld.value, set=set_ink,
                           number=_number_spec(fld), placeholder=fld.placeholderText,
                           read_only=fld.isReadOnly, signals=[panel.inkChanged])
        if name == "ink_name":
            ed = panel.ink_name

            def set_name(v, ed=ed):
                if not ed.isReadOnly():
                    ed.setText(str(v or ""))
                    panel.inkChanged.emit()                             # as the field's own edit does
            return Binding("text", e.label, "Shown with the loading (optional).", "Settings panel › Ink", ed,
                           get=ed.text, set=set_name, placeholder=ed.placeholderText, read_only=ed.isReadOnly,
                           signals=[panel.inkChanged])
        if name == "echem_tab":
            box = panel.echem_row.box
            return Binding("toggle", e.label, ST.HELP["echem_tab"], "Settings panel › Ink", box, get=box.isChecked,
                           set=box.setChecked, signals=[panel.echemToggled])
        return None
    if place == "win" and name == "ink":
        combo = win.ink_combo

        def items():
            return [(combo.itemData(i), combo.itemText(i), "") for i in range(combo.count())]
        return Binding("combo", e.label, combo.toolTip(), "Settings panel › Ink, and the header's ink", combo,
                       get=lambda: win._g4_ink, set=win.pick_ink, items=items(), items_fn=items,   # noqa: SLF001
                       signals=[panel.inkChanged])
    if place == "action":
        a = getattr(win, name)
        where = _menu_where(win, a)
        if e.action or not a.isCheckable():
            return Binding("action", e.label or _action_text(a), a.toolTip(), where, a, set=lambda _v, a=a: a.trigger(),
                           enabled=a.isEnabled)

        def set_checked(on, a=a):
            if a.isChecked() != bool(on):
                a.trigger()                                             # the menu's own path (its slot runs)
        return Binding("toggle", e.label or _action_text(a), a.toolTip(), where, a, get=a.isChecked, set=set_checked,
                       signals=[a.toggled])
    if place == "ws":
        ws = win.ws
        if name.startswith("opt."):
            k = name[4:]
            btn = ws.opt_btns[k]
            return Binding("toggle", e.label, btn.toolTip(), "Layer 2D toolbar › Overlays", btn, get=btn.isChecked,
                           set=lambda on, k=k: ws.set_option(k, bool(on)), signals=[btn.toggled])
        if name in ("ghost", "legend"):
            btn = ws.ghost_btn if name == "ghost" else ws.legend_btn
            where = "Build-up 3D toolbar" if name == "ghost" else "The views' toolbar"
            return Binding("toggle", e.label, btn.toolTip(), where, btn, get=btn.isChecked, set=btn.setChecked,
                           signals=[btn.toggled])
        if name == "solid":
            items = [("solid", "Solid", None, "The printed layers below as slabs of the bead width"),
                     ("lines", "Lines", None, "The printed layers below as tool-path lines")]
            return Binding("segs", e.label, ws.solid_btn.toolTip(), "Build-up 3D toolbar", ws.solid_btn,
                           get=lambda: "solid" if ws._solid else "lines",                       # noqa: SLF001
                           set=lambda v: ws.set_solid(v == "solid"), items=items)
        if name == "zscale":
            from . import view3d as V3
            items = [(str(z), f"× {z}", None, "True scale" if z == 1 else "Display only") for z in V3.Z_SCALES]
            return Binding("segs", e.label, ws.z_btn.toolTip(), "Build-up 3D toolbar", ws.z_btn,
                           get=lambda: str(ws._zscale), set=lambda v: ws.set_zscale(int(v)), items=items)  # noqa: SLF001
        return None
    if place == "opt":
        return _bind_opt(win, e, name)
    if place == "files":
        if name == "library":
            lib = win.library
            return Binding("folder", e.label, lib.root.toolTip(), "Library page", lib.root, get=lambda: str(lib.root_path()),
                           set=lambda _v: lib._browse(), signals=[lib.rootChanged])   # noqa: SLF001 — its Browse
        if name == "recent_projects":
            def clear():
                win.prefs.set("files/recent_projects", "[]")
                fill = getattr(win, "_g3_fill_recent", None)
                if callable(fill):
                    fill()
            return Binding("action", e.label, "Empty the menu's list of recent projects (the files stay).",
                           "Menu › Project › Recent projects", None, set=lambda _v: clear())
        return None
    if place == "records":
        rs = getattr(win, "records_settings", None)
        if rs is None:
            return None
        if name == "registry":
            return Binding("folder", e.label, rs.path.toolTip(), "Settings panel › Records", rs.path, get=rs.folder,
                           set=lambda _v: rs.choose(), signals=[rs.changed])
        if name == "runs":
            from .runs_page import K_RUNS, runs_folder

            def runs_get():
                return str(win.prefs.get(K_RUNS, "") or "")

            def runs_choose(_v):
                start = str(runs_folder(rs.folder(), runs_get() or None) or "")
                d = win.dialogs.folder("The folder of run records", start)
                if not d:
                    return
                sh = getattr(win, "_records_sheet", None)
                page = getattr(sh, "runs", None)
                if page is not None:
                    page.set_folder(d)                                  # the Runs tab's own path
                else:
                    win.prefs.set(K_RUNS, str(d))                       # what that path stores

            def runs_placeholder():
                f = runs_folder(rs.folder(), None)
                return f"the registry's {f.name} folder" if f is not None else "not set"
            return Binding("folder", e.label, "The folder of run records (remembered on this computer). Blank: the "
                           "registry folder's runs folder.", "Print records › Runs", K_RUNS, get=runs_get,
                           set=runs_choose, placeholder=runs_placeholder, signals=[rs.changed])
        return None
    if place == "about":
        if name == "version":
            from .. import appinfo as AI
            return Binding("info", e.label, "The running version (About has the build, git reference and licences).",
                           "About", None, get=lambda: f"{AI.APP_DISPLAY_NAME} {AI.version()}")
        if name == "update":
            aps = getattr(win, "app_settings", None)
            if aps is None:
                return None
            return Binding("toggle", e.label, aps.toggle.toolTip(), "Settings panel › App", aps.toggle,
                           get=aps.toggle.isChecked, set=aps.toggle.setChecked, enabled=aps.toggle.isEnabled)
        return None
    return None


def _bind_opt(win: Any, e: Entry, name: str) -> Optional[Binding]:
    """The optimizer sheet's options — bound to the sheet once it exists; before that, its defaults, read only."""
    from . import infill_controls as IC
    from ..optimize.contracts import INTENT_LABELS, INTENTS
    from .optimizer import INTENT_HELP, LOSS_LABEL, LOSS_TIP, TRIM_LABEL, TRIM_TIP
    sh = getattr(win, "_opt_sheet", None)
    live = sh is not None
    where = "Optimize for AJ…"
    off = dict(enabled=lambda: False, why_disabled=OPT_NOT_OPEN)
    if name == "intent":
        items = [(k, INTENT_LABELS[k], None, INTENT_HELP[k]) for k in INTENTS]
        if not live:
            return Binding("segs", e.label, INTENT_HELP["preserve"], where, None, get=lambda: "preserve", items=items,
                           **off)
        return Binding("segs", e.label, INTENT_HELP["preserve"], where, sh.intent, get=sh.intent.current,
                       set=lambda v: sh.intent.set_current(v, emit=True), items=items, signals=[sh.intent.changed])
    if name == "lose":                                  # 1.9 (D1f): on by default
        if not live:
            return Binding("toggle", e.label or LOSS_LABEL, LOSS_TIP, where, None, get=lambda: True, **off)
        return Binding("toggle", e.label or LOSS_LABEL, LOSS_TIP, where, sh.lose, get=sh.lose.isChecked,
                       set=sh.lose.setChecked, signals=[sh.lose.toggled])
    if name == "trim":
        if not live:
            return Binding("toggle", e.label or TRIM_LABEL, TRIM_TIP, where, None, get=lambda: False, **off)
        return Binding("toggle", e.label or TRIM_LABEL, TRIM_TIP, where, sh.allow, get=sh.allow.isChecked,
                       set=sh.allow.setChecked, signals=[sh.allow.toggled])
    if name.startswith("infill."):
        k = name[7:]
        inf = getattr(sh, "infill", None) if live else None
        if k == "cell":
            items = [(c, t, i, tip) for c, t, i, tip in IC.CELLS]
            if inf is None:
                return Binding("segs", e.label, IC.TITLE_TIP, where, None, get=lambda: "off", items=items, **off)
            return Binding("segs", e.label, IC.TITLE_TIP, where, inf.cell, get=inf.cell.current,
                           set=lambda v: inf.cell.set_current(v, emit=True), items=items, signals=[inf.changed])
        rng, default, tip = ((IC.DENSITY_RANGE, IC.DEFAULT_DENSITY, IC.DENSITY_TIP) if k == "density" else
                             (IC.SKIN_RANGE, IC.DEFAULT_SKIN, IC.SKIN_TIP))
        spec = {"min": rng[0], "max": rng[1], "suffix": " %" if k == "density" else ""}
        if inf is None:
            return Binding("spin", e.label, tip, where, None, get=lambda d=default: d, number=spec, **off)
        spin = inf.density if k == "density" else inf.skin
        return Binding("spin", e.label, tip, where, spin, get=spin.value, set=spin.setValue, number=spec,
                       enabled=lambda: inf.cell.current() not in (None, "off"),
                       why_disabled="Pick a lattice cell first.", signals=[inf.changed])
    return None


#: the Settings panel's groups in words (their keys in `SettingsPanel.groups()`)
PANEL_GROUPS = {"machine": "Machine & nozzle", "process": "Process", "process_more": "More process values",
                "ink": "Ink (electrode metrics)", "rules": "Rules & paths", "advanced": "Advanced",
                "records": "Records", "app": "App"}


def _panel_where(panel: Any, f: str) -> str:
    for key in panel.groups():
        if any(getattr(r, "key", None) == f for r in panel._group_rows.get(key, [])):   # noqa: SLF001
            return f"Settings panel › {PANEL_GROUPS.get(key, key)}"
    return "Settings panel"


def _menu_where(win: Any, a) -> str:
    """Where a menu action lives, in words ("Menu", "Menu › Project", "Tools")."""
    for menu, words in ((getattr(win, "project_menu", None), "Menu › Project"),
                        (getattr(getattr(win, "header", None), "tools_menu", None), "Tools menu"),
                        (getattr(win, "menu", None), "Menu")):
        if menu is not None and a in menu.actions():
            return words
    return "Menu"


# --------------------------------------------------------------------------- #
# the rows
# --------------------------------------------------------------------------- #
class NavRow(QWidget):
    """One setting in the navigator: its control bound to where the setting lives (`binding`)."""

    def __init__(self, e: Entry, b: Binding, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.entry, self.b = e, b
        self.setObjectName(f"navRow_{e.key.replace('.', '_')}")
        tip = b.help + (f"\n\nAlso in: {b.where}." if b.where else "")
        self.search_text = " ".join((b.label, b.help, e.group, dict(SECTIONS)[e.section], b.where)).casefold()
        self.control: Any = None
        self.param: Optional[ParamRow] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        k = b.kind
        if k == "number":
            fld = NumberField(**b.number, placeholder=b.placeholder())
            fld.valueEdited.connect(self._number_edited)
            self.param = ParamRow(e.key, b.label, fld, help_text=tip, field_w=118)
            if b.reset is not None:
                self.param.resetRequested.connect(self._reset)
            self.control = fld
            lay.addWidget(self.param)
        elif k == "spin":
            sp = QSpinBox()
            sp.setRange(int(b.number["min"]), int(b.number["max"]))
            sp.setSuffix(b.number.get("suffix", ""))
            sp.valueChanged.connect(lambda v: self._write(int(v)))
            self.param = ParamRow(e.key, b.label, sp, help_text=tip, field_w=118)
            self.control = sp
            lay.addWidget(self.param)
        elif k == "toggle":
            from .settings import ToggleRow
            row = ToggleRow(e.key, b.label, bool(b.get()), tip)
            row.setContentsMargins(0, 0, 0, 0)
            row.layout().setContentsMargins(0, 3, 0, 3)
            row.box.toggled.connect(lambda on: self._write(bool(on)))
            if e.note:
                from .settings import explain_row
                explain_row(row, _note_line(e.note), e.picture or e.note)
            self.control, self.toggle_row = row.box, row
            lay.addWidget(row)
        elif k == "segs":
            lay.addWidget(label(b.label, "label"))
            seg = SegmentedControl(b.items, current=str(b.get() or b.items[0][0]), stretch=True)
            seg.setToolTip(tip)
            seg.changed.connect(lambda key: self._write(key))
            self.control = seg
            lay.addWidget(seg)
        elif k == "combo":
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(14)
            combo.activated.connect(lambda i: self._write(combo.itemData(i)))
            self.param = ParamRow(e.key, b.label, combo, help_text=tip, field_w=220)
            self.control = combo
            self._fill_combo()
            lay.addWidget(self.param)
        elif k == "text":
            ed = QLineEdit()
            ed.setPlaceholderText(b.placeholder())
            ed.textEdited.connect(lambda t: self._write(t))
            self.param = ParamRow(e.key, b.label, ed, help_text=tip, field_w=220)
            self.control = ed
            lay.addWidget(self.param)
        elif k == "folder":
            top = QHBoxLayout()
            top.setSpacing(8)
            lb = label(b.label, "label")
            lb.setToolTip(tip)
            top.addWidget(lb, 1)
            choose = Button("Choose…", "secondary", icon_name="folder-open", tooltip=tip)
            choose.clicked.connect(lambda: self._write(None))
            top.addWidget(choose, 0)
            lay.addLayout(top)
            ed = QLineEdit()
            ed.setReadOnly(True)
            ed.setToolTip(tip)
            self.control, self.choose = ed, choose
            lay.addWidget(ed)
        elif k == "action":
            btn = Button(b.label.replace("&", "&&"), "secondary", tooltip=tip)
            btn.clicked.connect(lambda: self._write(None))
            self.control = btn
            row = QHBoxLayout()
            row.addWidget(btn, 0)
            row.addStretch(1)
            lay.addLayout(row)
        elif k == "info":
            row = QHBoxLayout()
            lb = label(b.label, "muted")
            lb.setToolTip(tip)
            row.addWidget(lb, 0)
            self.value_lbl = label("", "value")
            self.value_lbl.setToolTip(tip)
            row.addWidget(self.value_lbl, 1)
            self.control = self.value_lbl
            lay.addLayout(row)
        self.setMinimumHeight(T.SIZE["row_h"])
        self.refresh()

    # ------------------------------------------------------------------ write / read
    def _write(self, v: Any) -> None:
        if not self.b.enabled():
            return
        nav = self._nav()
        if nav is not None and self.b.kind == "action":
            nav.close_sheet()                       # one sheet at a time: the navigator closes before another opens
        self.b.set(v)
        if nav is not None and self.b.kind != "action":
            nav.refresh()

    def _number_edited(self, v: Any) -> None:
        if self.control.isValid():
            self._write(v)

    def _reset(self) -> None:
        if self.b.reset is not None:
            self.b.reset()
        nav = self._nav()
        if nav is not None:
            nav.refresh()

    def _nav(self) -> Optional["SettingsSheet"]:
        w = self.parentWidget()
        while w is not None and not isinstance(w, SettingsSheet):
            w = w.parentWidget()
        return w

    def _fill_combo(self) -> None:
        if self.b.items_fn is not None:
            self.b.items = self.b.items_fn()
        combo = self.control
        with QSignalBlocker(combo):
            combo.clear()
            for data, text, tip in self.b.items:
                combo.addItem(text, data)
                if tip:
                    combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)

    def refresh(self) -> None:
        """Show the value where the setting lives (signals of this row's control blocked: nothing is written)."""
        b, c = self.b, self.control
        on = bool(b.enabled())
        k = b.kind
        if k in ("number", "spin", "toggle", "segs", "combo", "text"):
            c.setEnabled(on and not b.read_only())
            if self.param is not None:
                self.param.setEnabled(on)
        if k == "number":
            v = b.get()
            if not (c.hasFocus() and c.isValid() and c.value() == v):   # never under the cursor of a typing user
                with QSignalBlocker(c):
                    c.setValue(v)
                    c.setPlaceholderText(b.placeholder())
            if b.changed is not None:
                self.param.set_changed(bool(b.changed()), can_reset=b.reset is not None)
            if b.tags is not None:
                self.param.set_tags(*b.tags())
        elif k == "spin":
            with QSignalBlocker(c):
                c.setValue(int(b.get()))
        elif k == "toggle":
            with QSignalBlocker(c):
                c.setChecked(bool(b.get()))
        elif k == "segs":
            cur = str(b.get() or "")
            if cur and cur != c.current():
                c.set_current(cur, emit=False)
        elif k == "combo":
            if b.items_fn is not None:
                self._fill_combo()
            i = c.findData(b.get())
            with QSignalBlocker(c):
                c.setCurrentIndex(max(0, i) if c.count() else -1)
        elif k == "text":
            t = str(b.get() or "")
            if not (c.hasFocus() and c.text() == t):
                with QSignalBlocker(c):
                    c.setText(t)
        elif k == "folder":
            c.setText(str(b.get() or ""))
            c.setPlaceholderText(b.placeholder() or "not set")
        elif k == "action":
            c.setEnabled(on)
        elif k == "info":
            c.setText(str(b.get() or ""))
        if not on and b.why_disabled:
            self.setToolTip(b.why_disabled)
        elif self.toolTip():
            self.setToolTip("")

    def value(self) -> Any:
        """What the row shows (tests)."""
        c, k = self.control, self.b.kind
        return {"number": lambda: c.value(), "spin": lambda: c.value(), "toggle": lambda: c.isChecked(),
                "segs": lambda: c.current(), "combo": lambda: c.currentData(), "text": lambda: c.text(),
                "folder": lambda: c.text(), "info": lambda: c.text()}.get(k, lambda: None)()

    def matches(self, q: str) -> bool:
        return not q or q.casefold() in self.search_text


# --------------------------------------------------------------------------- #
# the sheet
# --------------------------------------------------------------------------- #
class SettingsSheet(Sheet):
    """The Settings navigator over the window (`win`): sections on the left, their settings on the right."""

    def __init__(self, win: Any) -> None:
        super().__init__(win.centralWidget(), "Settings", width=980, tall=True,
                         subtitle="Every setting in one place. The same controls as the panels: a change shows in both.")
        self.win = win
        self.rows: dict[str, NavRow] = {}
        self.pages: dict[str, QWidget] = {}
        self._page_rows: dict[str, list] = {}
        self._group_heads: dict[str, list] = {}
        self._connected: set = set()
        self._opt_live: Optional[bool] = None
        self.page_line: dict[str, QWidget] = {}
        self.body.setContentsMargins(16, 12, 16, 16)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        wrap = QHBoxLayout()
        wrap.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.search = SearchField("Search every setting")
        self.search.textChanged.connect(self._filter)
        left.addWidget(self.search)
        self.list = QListWidget()
        self.list.setObjectName("settingsNavList")
        self.list.setFrameShape(QFrame.Shape.NoFrame)
        self.list.setFixedWidth(200)
        self.list.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        for sid, title in SECTIONS:
            it = QListWidgetItem(title)
            it.setData(Qt.ItemDataRole.UserRole, sid)
            self.list.addItem(it)
        self.list.currentRowChanged.connect(self._row_picked)
        left.addWidget(self.list, 1)
        self.no_match = label("", "muted", wrap=True)
        self.no_match.hide()
        left.addWidget(self.no_match)
        wrap.addLayout(left, 0)
        self.stack = QStackedWidget()
        for sid, _title in SECTIONS:
            self.stack.addWidget(self._page(sid))
        wrap.addWidget(self.stack, 1)
        self.body.addLayout(wrap, 1)
        self.list.setCurrentRow(0)

    # ------------------------------------------------------------------ build
    def _page(self, sid: str) -> QWidget:
        sc = QScrollArea()
        sc.setObjectName(f"settingsNavPage_{sid}")
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 8, 8)
        v.setSpacing(6)
        sc.setWidget(inner)
        self.pages[sid] = sc
        self._fill(sid)
        return sc

    def _fill(self, sid: str) -> None:
        """(Re)build a section's rows from the index (the Optimizer section again once its sheet exists)."""
        from .widgets import clear_layout
        v = self.pages[sid].widget().layout()
        clear_layout(v)
        for e in [e for e in INDEX if e.section == sid]:
            self.rows.pop(e.key, None)
        self._page_rows[sid] = []
        self._group_heads[sid] = []
        line = SECTION_LINES[sid]
        if sid == "optimizer":
            self._opt_live = getattr(self.win, "_opt_sheet", None) is not None
            line = SECTION_LINES[sid] if self._opt_live else OPT_NOT_OPEN
        cap = label(line, "caption", wrap=True)
        v.addWidget(cap)
        self.page_line[sid] = cap
        group = None
        for e in [e for e in INDEX if e.section == sid]:
            b = bind(self.win, e)
            if b is None:
                continue
            if e.group != group:
                group = e.group
                head = overline(group)
                head.setContentsMargins(0, 8, 0, 2)
                v.addWidget(head)
                self._group_heads[sid].append((head, group))
            row = NavRow(e, b)
            self.rows[e.key] = row
            self._page_rows[sid].append(row)
            v.addWidget(row)
            for s in b.signals:
                if (id(s), sid) not in self._connected:
                    self._connected.add((id(s), sid))
                    s.connect(self._source_changed)
        if sid == "optimizer":                                  # its Preserve line, under Preserve only
            r = self.rows.get("opt.trim")
            if r is not None and hasattr(r, "toggle_row"):
                from .optimizer import TRIM_PRESERVE_LINE
                pl = label(TRIM_PRESERVE_LINE, "caption", wrap=True)
                col = r.toggle_row.layout().itemAt(r.toggle_row.layout().count() - 1).layout()
                if col is not None:
                    col.insertWidget(2, pl)
                r.preserve_line = pl
        v.addStretch(1)

    # ------------------------------------------------------------------ show / sync
    def open_sheet(self, section: Optional[str] = None) -> None:
        live = getattr(self.win, "_opt_sheet", None) is not None
        if live != self._opt_live:
            self._fill("optimizer")
        self.refresh()
        if section:
            self.show_section(section)
        super().open_sheet()

    def _place(self) -> None:
        r = self.rect()
        w = min(self._w, max(320, r.width() - 64))
        h = max(200, int(r.height() * 0.88))
        self.card.setGeometry((r.width() - w) // 2, max(16, (r.height() - h) // 2), w, h)

    def _source_changed(self, *_a) -> None:
        if self.isVisible():
            self.refresh()

    def refresh(self) -> None:
        """Every row shows the value where its setting lives."""
        for r in list(self.rows.values()):
            try:
                r.refresh()
            except RuntimeError:                    # a source widget deleted with its sheet: rebuilt on next open
                pass
        r = self.rows.get("opt.trim")
        pl = getattr(r, "preserve_line", None) if r is not None else None
        if pl is not None:
            it = self.rows.get("opt.intent")
            pl.setVisible(it is None or it.value() == "preserve")

    def show_section(self, sid: str) -> None:
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == sid:
                self.list.setCurrentRow(i)
                return

    def section(self) -> str:
        it = self.list.currentItem()
        return str(it.data(Qt.ItemDataRole.UserRole)) if it is not None else ""

    def _row_picked(self, i: int) -> None:
        if i >= 0:
            self.stack.setCurrentIndex([s for s, _t in SECTIONS].index(self.list.item(i).data(Qt.ItemDataRole.UserRole)))

    def _filter(self, text: str) -> None:
        q = text.strip()
        first = None
        for i, (sid, title) in enumerate(SECTIONS):
            rows = self._page_rows.get(sid, [])
            hits = [r for r in rows if r.matches(q)]
            for r in rows:
                r.setVisible(r in hits)
            shown = {r.entry.group for r in hits}
            for head, group in self._group_heads.get(sid, []):
                head.setVisible(group in shown)
            item = self.list.item(i)
            item.setHidden(bool(q) and not hits)
            item.setText(f"{title} · {len(hits)}" if q and hits else title)
            if hits and first is None and q:
                first = i
        if first is not None:                       # a search shows the first section that has a match
            self.list.setCurrentRow(first)
        none = bool(q) and first is None
        self.no_match.setText(f"No setting matches “{q}”." if none else "")
        self.no_match.setVisible(none)

    def focus_key(self, key: str) -> Optional[NavRow]:
        """Show the section of `key` and scroll to its row (the row, or None)."""
        e = entry(key)
        r = self.rows.get(key)
        if e is None or r is None:
            return None
        self.show_section(e.section)
        self.pages[e.section].ensureWidgetVisible(r, 0, 40)
        return r

    def retheme(self, theme: str) -> None:
        super().retheme(theme)
        self.refresh()


# --------------------------------------------------------------------------- #
# the window's side
# --------------------------------------------------------------------------- #
class SettingsNavMixin:
    """MainWindow: `open_settings_nav` (the logo, the wordmark, *Settings…*, Ctrl+,) and the navigator's sync hook."""

    _settings_nav: Optional[SettingsSheet] = None

    def open_settings_nav(self, section: Optional[str] = None) -> SettingsSheet:
        if self._settings_nav is None:
            self._settings_nav = SettingsSheet(self)
        self._settings_nav.open_sheet(section)
        return self._settings_nav

    def settings_nav_sync(self) -> None:
        """A setting changed where no signal says so (the menu's own check marks are set with signals blocked)."""
        nav = self._settings_nav
        if nav is not None and nav.isVisible():
            nav.refresh()


def app_setting_sources(win: Any) -> dict[str, Any]:
    """{index key: the control that holds it} for every setting this window offers, found from the window's own widgets
    (not from `INDEX`) — what the tests hold the index against."""
    from PySide6.QtGui import QAction
    out: dict[str, Any] = {}
    p = win.settings
    if not getattr(p, "_error", None):
        out["panel.nozzle"] = p.preset_combo
        for f, row in p.rows().items():
            out[f"panel.num.{f}" if f not in ("passes", "workers") else f"panel.{f}"] = row.field
        out["panel.confirm"] = p.confirm
        for k, row in p.toggles().items():
            out[f"panel.toggle.{k}"] = row.box
        for k, row in p.segs().items():
            out[f"panel.seg.{k}"] = row.seg
        for k, fld in getattr(p, "_ink_fields", {}).items():
            out[f"panel.ink.{k}"] = fld
        out["panel.ink_name"] = p.ink_name
        out["panel.echem_tab"] = p.echem_row.box
    if getattr(win, "ink_combo", None) is not None:
        out["win.ink"] = win.ink_combo
    for attr, a in vars(win).items():
        if isinstance(a, QAction) and a.isCheckable() and attr.startswith("a_"):
            out[f"action.{attr}"] = a
    ws = win.ws
    for k, btn in (getattr(ws, "opt_btns", None) or {}).items():
        out[f"ws.opt.{k}"] = btn
    for k, attr in (("ghost", "ghost_btn"), ("solid", "solid_btn"), ("zscale", "z_btn"), ("legend", "legend_btn")):
        if getattr(ws, attr, None) is not None:
            out[f"ws.{k}"] = getattr(ws, attr)
    sh = getattr(win, "_opt_sheet", None)
    if sh is not None:
        out["opt.intent"], out["opt.trim"], out["opt.lose"] = sh.intent, sh.allow, sh.lose
        out["opt.infill.cell"], out["opt.infill.density"], out["opt.infill.skin"] = (sh.infill.cell, sh.infill.density,
                                                                                      sh.infill.skin)
    out["files.library"] = win.library.root
    rs = getattr(win, "records_settings", None)
    if rs is not None:
        from .runs_page import K_RUNS
        out["records.registry"], out["records.runs"] = rs.path, K_RUNS
    aps = getattr(win, "app_settings", None)
    if aps is not None:
        out["about.update"] = aps.toggle
    return {k: v for k, v in out.items() if k not in NOT_SETTINGS}


__all__ = ["INDEX", "Entry", "Binding", "SECTIONS", "NOT_SETTINGS", "SettingsSheet", "SettingsNavMixin", "NavRow",
           "bind", "entry", "app_setting_sources"]
