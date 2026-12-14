"""1.9: one central Settings navigator, and the two options that can leave material out, named and explained in place.

* The navigator (`gui.settings_nav`) lists every setting of the app: every input of the Settings panel, every checkable
  menu choice, every toggle of the views' toolbar and every option of the optimizer sheet is in its index (found from
  the window's own widgets, not from the index). The logo and the wordmark open it; so do *Settings…* and Ctrl+,.
* One source of truth: a change in the navigator shows where the setting lives, and the other way round; a change made
  in the navigator is undone and saved in a project like the same change in the panel.
* The Slice option *Keep thin features as one trace* and the optimizer's *Also offer a trimmed design* say in place what
  they do, with a before / after picture marked as an illustration; no text says "never by removing" beside them; the
  command line's wording is unchanged.
* No app text names a command-line flag; the calibration page's intro is one caption line.

Offscreen; the window of `test_v11_g3.make_win`; SYNTHETIC fixtures (SYNTH_mushroom) where a slice is needed."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402

from .test_gui_app import qapp  # noqa: E402,F401
from .test_v11_g3 import close_win, make_win, pump, sliced_mushroom, user_click, user_edit, wait  # noqa: E402

GUI = Path(__file__).resolve().parents[1] / "gui"


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from ajslice.ui import jobs as J
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    w = make_win(tmp_path, monkeypatch)
    yield w
    close_win(w)


def _nav(win, section=None):
    nav = win.open_settings_nav(section)
    pump(0.1)
    assert nav.isVisible()
    return nav


# --------------------------------------------------------------------------------------------- the index
@pytest.mark.tier0
def test_the_index_is_well_formed():
    from ajslice.gui import settings_nav as N
    keys = [e.key for e in N.INDEX]
    assert len(keys) == len(set(keys)), "an index key twice"
    assert {e.section for e in N.INDEX} == {s for s, _ in N.SECTIONS}, "a section with no setting, or an unknown one"
    assert not set(keys) & set(N.NOT_SETTINGS)
    for e in N.INDEX:
        assert e.key.split(".")[0] in ("panel", "win", "action", "ws", "opt", "files", "records", "about"), e.key
        assert len(N.SECTION_LINES[e.section]) <= 100


def test_every_setting_of_the_window_is_in_the_index(win):
    """Found from the window's own widgets: the Settings panel's inputs, the checkable menu choices, the views' toolbar
    toggles — each is the control of a navigator row (or named as not a setting)."""
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QSpinBox
    from ajslice.gui import settings_nav as N
    from ajslice.gui.widgets import SearchField, SegmentedControl
    src = N.app_setting_sources(win)
    assert not [k for k in src if N.entry(k) is None], "a setting of the window missing from the index"
    nav = _nav(win)
    targets = {id(r.b.target) for r in nav.rows.values() if r.b.target is not None}
    unbound = [e.key for e in N.INDEX if e.key not in nav.rows]
    assert unbound == ["about.update"], unbound         # the update check is off in this build (no control to bind)
    # the Settings panel, widget by widget
    p = win.settings
    found = []
    for cls in (QCheckBox, QComboBox, QLineEdit, QSpinBox, SegmentedControl):
        found += [w for w in p.findChildren(cls)
                  if not isinstance(w, SearchField) and not isinstance(w.parentWidget(), QComboBox)]
    missing = [f"{type(w).__name__} {w.accessibleName() or w.toolTip()[:50]!r}" for w in found if id(w) not in targets]
    assert not missing, "a Settings panel input the navigator does not show:\n" + "\n".join(missing)
    # every checkable choice the window keeps as an action
    acts = [n for n, a in vars(win).items() if isinstance(a, QAction) and a.isCheckable() and n.startswith("a_")]
    assert acts and all(f"action.{n}" in nav.rows for n in acts), acts
    # the views' toolbar toggles
    ws = win.ws
    for k, b in ws.opt_btns.items():
        assert f"ws.opt.{k}" in nav.rows or f"ws.opt.{k}" in N.NOT_SETTINGS, k
    for b in (ws.ghost_btn, ws.legend_btn, ws.z_btn):
        assert id(b) in targets
    assert len(N.INDEX) >= 60


def test_the_logo_the_wordmark_and_ctrl_comma_open_it(win):
    from PySide6.QtTest import QTest
    h = win.header
    assert h.word.text() == "Tartnik" and not h.mark.pixmap().isNull()        # still the logo and the wordmark
    for w in (h.mark, h.word):
        nav = getattr(win, "_settings_nav", None)
        if nav is not None:
            nav.close_sheet()
        QTest.mouseClick(w, Qt.MouseButton.LeftButton)
        pump(0.1)
        assert win._settings_nav is not None and win._settings_nav.isVisible()
        assert w.cursor().shape() == Qt.CursorShape.PointingHandCursor and "Settings" in w.toolTip()
    win._settings_nav.close_sheet()
    assert win.a_settings in win.menu.actions() and "Ctrl+," in [s.toString() for s in win.a_settings.shortcuts()]
    win.a_settings.trigger()
    pump(0.1)
    assert win._settings_nav.isVisible()
    from ajslice.gui.sheets import APP_KEYS
    assert any(k == "Ctrl+," for k, _ in APP_KEYS)


# --------------------------------------------------------------------------------------------- one source of truth
@pytest.mark.parametrize("preset", [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300LFP")])
def test_a_change_in_either_place_shows_in_both(win, preset):
    from ajslice.services import helpers as H
    p = win.settings
    p.set_nozzle(next(n for n in H.nozzle_options() if str(n) == preset))
    pump(0.05)
    assert str(p.nozzle()) == preset
    nav = _nav(win, "process")
    row = nav.rows["panel.num.critical_angle_deg"]
    user_edit(win, row.control, "37")
    assert p.rows()["critical_angle_deg"].field.value() == 37.0 and p.state().prof.critical_angle_deg == 37.0
    assert p.field_changed("critical_angle_deg") and row.param.reset.isVisibleTo(row.param)
    p.set_field("layer_height_um", 2.5)                      # the panel's edit: the navigator shows it
    pump(0.05)
    assert nav.rows["panel.num.layer_height_um"].value() == 2.5
    user_click(win, row.param.reset)                         # the navigator's reset = the panel's reset
    assert p.rows()["critical_angle_deg"].field.value() == p._defaults["critical_angle_deg"]
    # a slice rule, a segmented choice, a view option, a menu choice
    nav.show_section("slice")
    pump(0.05)
    t = nav.rows["panel.toggle.thin_widen"]
    user_click(win, t.control)
    assert p.toggles()["thin_widen"].box.isChecked() is False and p.state().thin == "drop"
    p.toggles()["thin_widen"].box.setChecked(True)
    pump(0.05)
    assert t.value() is True
    seg = nav.rows["panel.seg.print_order"]
    user_click(win, seg.control.button("chain"))
    assert p.state().order == "chain"
    nav.show_section("views")
    pump(0.05)
    user_click(win, nav.rows["ws.opt.bead"].control)
    assert win.ws.opt_btns["bead"].isChecked()
    user_click(win, nav.rows["action.a_theme"].control)
    assert win.theme == "light" and nav.rows["action.a_theme"].value() is False
    win.set_panel("right", False)                            # set with its signals blocked: the navigator follows
    assert nav.rows["action.a_right"].value() is False
    win.set_engineering(True)
    assert nav.rows["action.a_detail"].value() is True
    # the navigator keeps no value: closed, changed in the panel, opened again
    nav.close_sheet()
    p.toggles()["cal_box"].box.setChecked(True)
    nav = _nav(win, "slice")
    assert nav.rows["panel.toggle.cal_box"].value() is True


def test_a_change_made_in_it_is_undone_and_saved_like_the_panels(win):
    p = win.settings
    nav = _nav(win, "process")
    before = p.rows()["clearance_um"].field.value()
    user_edit(win, nav.rows["panel.num.clearance_um"].control, "75")
    assert wait(lambda: win.undo.stack.can_undo(), 5)
    assert p.rows()["clearance_um"].field.value() == 75.0
    data, _members = win.g3_capture()
    assert data["settings"]["values"]["clearance_um"] == 75.0         # what a project saves
    win.do_undo()
    pump(0.1)
    assert p.rows()["clearance_um"].field.value() == before
    assert nav.rows["panel.num.clearance_um"].value() == before       # and the navigator shows the undone value


def test_search_finds_a_setting_in_any_section(win):
    nav = _nav(win)
    nav.search.setText("trimmed")
    pump(0.05)
    shown = [nav.list.item(i).text() for i in range(nav.list.count()) if not nav.list.item(i).isHidden()]
    assert shown == ["Optimizer · 1"] and nav.section() == "optimizer"
    nav.search.setText("thin features")
    pump(0.05)
    first = next(nav.list.item(i) for i in range(nav.list.count()) if not nav.list.item(i).isHidden())
    assert nav.list.currentItem() is first                    # a search shows its first section with a match
    nav.show_section("slice")
    pump(0.05)
    assert nav.rows["panel.toggle.thin_widen"].isVisibleTo(nav)
    assert not nav.rows["panel.toggle.cal_box"].isVisibleTo(nav)
    nav.search.setText("zzzz no such setting")
    pump(0.05)
    assert nav.no_match.isVisibleTo(nav) and "No setting matches" in nav.no_match.text()
    nav.search.clear()
    pump(0.05)
    assert all(not nav.list.item(i).isHidden() for i in range(nav.list.count()))


@pytest.mark.slow
def test_the_optimizer_options_follow_its_sheet(win):
    """Before the sheet exists: its defaults, read only, and why. After: bound to the sheet's own controls."""
    nav = _nav(win, "optimizer")
    tr = nav.rows["opt.trim"]
    assert not tr.control.isEnabled() and tr.value() is False and "Optimize for AJ" in nav.page_line["optimizer"].text()
    nav.close_sheet()
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    pump(0.1)
    sh.close_sheet()
    nav = _nav(win, "optimizer")
    tr = nav.rows["opt.trim"]
    assert tr.control.isEnabled() and tr.b.target is sh.allow
    user_click(win, tr.control)
    assert sh.allow.isChecked()
    user_click(win, nav.rows["opt.intent"].control.button("solid"))
    assert sh.intent.current() == "solid" and not tr.preserve_line.isVisibleTo(nav)
    assert not sh.trim_preserve.isVisibleTo(sh)              # the sheet's own Preserve line follows its intent too
    sh.intent.set_current("preserve", emit=True)
    pump(0.05)
    assert nav.rows["opt.intent"].value() == "preserve" and tr.preserve_line.isVisibleTo(nav)
    user_click(win, nav.rows["opt.infill.cell"].control.button("node"))
    assert sh.infill.value()["cell"] == "node" and nav.rows["opt.infill.density"].control.isEnabled()


# --------------------------------------------------------------------------------------------- the two removal options
def test_the_two_removal_options_are_named_and_explained_in_place(win):
    from ajslice.gui import optimizer as O
    from ajslice.gui import settings as ST
    from ajslice.gui.illustrations import MARK, OptionPicture
    from ajslice.optimize import candidates as C
    from ajslice.services import plain as P
    thin = win.settings.toggles()["thin_widen"]
    assert thin.text.text() == "Keep thin features as one trace" == ST.TOGGLES["thin_widen"][1]
    assert thin.note.text() == ST.THIN_LINE and len(ST.THIN_LINE) <= 100 and "left out" in ST.THIN_LINE
    assert isinstance(thin.picture, OptionPicture) and thin.picture.kind == "thin"
    assert MARK in thin.picture.toolTip() or thin.picture.toolTip().startswith("Illustration")
    # the optimizer's: its name, its line, its Preserve line, its picture — and the app text that names the box
    assert O.TRIM_LABEL == "Also offer a trimmed design"
    for line in (O.TRIM_LINE, O.TRIM_PRESERVE_LINE):
        assert len(line) <= 100
    assert O.TRIM_LABEL in C.REMOVAL_APP and O.TRIM_LABEL in P.APP_CONTROL_FOR_FLAG["--allow-removal"]
    assert C.cli_text("What could work: " + C.REMOVAL_APP + ".") == "What could work: " + C.REMOVAL_CLI + "."
    assert C.REMOVAL_CLI == "allowing removal of material (--allow-removal)"      # the command line is unchanged
    assert P.app_text("x (--allow-removal)") == "x (the “Also offer a trimmed design” box)"
    # no sentence says it never removes, beside an option that removes
    never = re.compile(r"never (by )?remov", re.I)
    for text in (O.SUBTITLE, O.SUBTITLE_SHORT, *O.INTENT_HELP.values(), *O.INTENT_LINE.values(), O.TRIM_TIP,
                 P.OPT_ACTION_DEFAULT, win.inspector.verdict.b_opt.toolTip(), ST.HELP["thin_widen"]):
        assert not never.search(text), text
    hits = [f"{f.name}: {m.group(0)}" for f in sorted(GUI.glob("*.py"))
            for m in never.finditer(f.read_text(encoding="utf-8"))]
    assert not hits, hits
    assert "Nothing is removed except the open gaps of a jointed design" in O.SUBTITLE    # (test_v11_gui2's line)


@pytest.mark.parametrize("kind", [pytest.param("thin", id="thin"), pytest.param("trim", id="trim")])
def test_the_pictures_draw_in_both_themes(qapp, kind):
    from ajslice.gui import style as S
    from ajslice.gui.illustrations import PANELS, OptionPicture
    from PySide6.QtWidgets import QApplication
    for theme in ("dark", "light"):
        S.apply(QApplication.instance(), theme)
        pic = OptionPicture(kind)
        pic.resize(260, pic.height())
        img = pic.grab().toImage()
        assert not img.isNull() and img.width() == 260
        colours = {img.pixel(x, y) for x in range(0, 260, 7) for y in range(0, pic.height(), 5)}
        assert len(colours) > 4, (kind, theme)                # something drawn, not a blank box
        assert pic.panels() == PANELS[kind]
        pic.deleteLater()
    S.apply(QApplication.instance(), "dark")
    with pytest.raises(ValueError):
        OptionPicture("other")


# --------------------------------------------------------------------------------------------- text
def test_the_navigator_and_the_explained_options_follow_the_text_rules(win):
    from .test_v13_ui_text import violations, walk
    nav = _nav(win)
    bad = []
    for sid, _t in __import__("ajslice.gui.settings_nav", fromlist=["SECTIONS"]).SECTIONS:
        nav.show_section(sid)
        pump(0.05)
        bad += [f"[{sid}] {why}: {it.path}: {it.text[:120]!r}" for why, it in violations(walk(nav))]
    nav.close_sheet()
    p = win.settings
    p.search.setText("thin features")
    pump(0.1)
    bad += [f"[panel] {why}: {it.path}: {it.text[:120]!r}" for why, it in violations(walk(p))]
    assert not bad, "\n".join(bad)


#: strings of other packages' files in this wave that still name the command line (reworded when they merge)
CLI_LEFT: set = set()   # every user-visible command-line word is gone (1.9)
CLI_WORDS = re.compile(r"(?<![\w-])--[a-z][a-z-]+|\bCLI:|\bCLI's\b|\bAJSLICE_[A-Z_]+=")


def test_no_app_text_names_the_command_line():
    """Labels, captions and tooltips in the app say what a control does, never its command-line flag. (`app.py` and
    `help.py --pdf` are the command line of the app itself; "Copy CLI" copies a command line on purpose.)"""
    from .test_v12_ui_strings import _gui_files, _strings
    hits = []
    for f in _gui_files():
        if f.name == "app.py":
            continue
        for ln, s, _tip in _strings(f):
            if not CLI_WORDS.search(s) or re.fullmatch(r"--[a-z-]+", s.strip()):
                continue
            if any(f.name == n and s.startswith(start) for n, start in CLI_LEFT):
                continue
            hits.append(f"{f.name}:{ln}: {s[:100]!r}")
    assert not hits, "\n".join(hits)


def test_the_calibration_intro_is_one_caption_line():
    from ajslice.gui import calib_page as CP
    assert len(CP.ONE_INTRO) <= 100 and "\n" not in CP.ONE_INTRO
    assert CP.ONE_INTRO_TIP.startswith("One image of the whole printed coupon is enough")
    assert "label(ONE_INTRO," in (GUI / "calib_page.py").read_text(encoding="utf-8")
