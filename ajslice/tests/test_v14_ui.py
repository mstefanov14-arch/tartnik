"""
v1.4 (2026-11-08), *Find a size* above *Lattice infill*, and, the readability pass.

Find a size sits above the lattice infill option, since it applies to any geometry, not only the lattice infill.
The software reads as if a person designed it: options are enabled only after the steps they need, or done in
parallel when ticked.

Findings of the blind review of 1.3.0 (R01–R30).  SYNTHETIC inputs only (fixtures/synthetic, fixtures/optimizer/synthetic
or built here); the optimizer sheet runs the contract stub (`_v10_stub_optimizer`), one property each.
"""
from __future__ import annotations

import re
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from ajslice.gui import adapters as A  # noqa: E402
from ajslice.gui import optimizer as OPT  # noqa: E402
from ajslice.gui import tokens as T  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402

from .test_gui_app import TILT30, load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401
from .test_v10_gui_optimizer import run_sheet, sliced_mushroom, stub  # noqa: E402,F401

NAME_OR_DATE = re.compile(r"\bMike\b|20\d\d-\d\d-\d\d|\b[a-z]+_[a-z_]+\b|\[(ASSUMED|VERIFY|MISSING)")


def _y(w, top) -> int:
    return w.mapTo(top, w.rect().topLeft()).y()


# --------------------------------------------------------------------------- #
# Find a size in the size block (R01, R02, R25), Max width (R12)
# --------------------------------------------------------------------------- #
def test_find_a_size_sits_under_the_size_above_the_infill(win, stub):
    """R01: the envelope, then *Find a size* (and its panel), then … *Lattice infill*; *Run* alone at the bottom."""
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    pump(0.2)
    setup = sh.pages.widget(0)
    y_env, y_find, y_inf, y_run = (_y(w, setup) for w in (sh.env_pages, sh.find_btn, sh.infill, sh.run))
    assert y_env < y_find < y_inf < y_run
    assert _y(sh.find_panel, setup) < y_inf                     # its progress / table / Use open right under it
    assert sh.run.parentWidget() is not sh.find_btn.parentWidget() or abs(_y(sh.run, setup) - y_find) > 100
    row = [sh.run.parentWidget().layout().itemAt(i).widget() for i in range(sh.run.parentWidget().layout().count())]
    assert sh.find_btn not in row


def test_find_a_size_scrolls_its_panel_into_view(win, stub):
    """R02: at a small window the sheet scrolls to the Find-a-size panel (it starts below the fold otherwise)."""
    win.resize(1366, 600)
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    pump(0.2)
    sh.find_panel.show()
    sh.find_table.setMinimumHeight(500)
    sh.find_use.show()
    pump(0.1)
    sh.scroll.verticalScrollBar().setValue(0)
    sh.reveal(sh.find_use)
    pump(0.2)
    vp = sh.scroll.viewport()
    y = sh.find_use.mapTo(vp, sh.find_use.rect().topLeft()).y()
    assert 0 <= y and y + sh.find_use.height() <= vp.height()


def test_find_a_size_caption_has_one_time_figure():
    """R25: the caption says the heights (no per-run budget); the budget is its tooltip."""
    import inspect
    src = inspect.getsource(OPT.OptimizerSheet.start_find_size)
    assert "s each" not in src and "PROBE_CHAIN_BUDGET_S:.0f} s." in src


def test_max_width_is_blank_unless_typed(win, stub):
    """R12: no "Max width 8000 µm" from nowhere — blank = no limit, and the size line is in µm."""
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    assert sh.width.value() is None and sh.width.placeholderText() == "no limit"
    req = sh.request()
    assert req["max_width_um"] is None and sh.params()["max_width_mm"] is None
    assert "wide" not in sh.size_from.text() and " mm" not in sh.size_from.text()
    assert OPT.size_line({"mode": "height", "height_um": 100.0, "max_width_um": 8000.0}) == \
        "100 µm tall · ≤ 8,000 µm wide"
    assert [sh.env_mode.button(k).text() for k in sh.env_mode.keys()][-1] == "Fit in a box"     # R17: one name


# --------------------------------------------------------------------------- #
# R03, R10 — Use in view; the infill asked for reaches the run, its absence says why
# --------------------------------------------------------------------------- #
def test_use_buttons_stay_in_view_in_the_footer(win, stub):
    """R03: one *Use A / B …* per design in the sheet's footer (never scrolled away); they open the design."""
    sliced_mushroom(win)
    sh = run_sheet(win)
    assert sh.foot_frame.isVisible() and sh.use_btns
    assert [b.text() for b in sh.use_btns] == [f"Use {chr(65 + i)}" for i in range(len(sh.use_btns))]
    assert sh.use_btns[0].property("role") == "primary"                  # the best first
    got = []
    sh.useRequested.connect(got.append)
    sh.use_btns[-1].click()
    assert got and got[0] is sh.panes[len(sh.panes) - 1].candidate
    sh.pages.setCurrentIndex(0)
    assert not sh.foot_frame.isVisible()                                   # (the setup page has Run)


def test_the_infill_reaches_the_run():
    """R10 (found 2026-11-08): 1.3's `run_params` dropped *Lattice infill* — the worker never ran it."""
    prm = {"intent": "solid", "target_height_mm": 0.1, "max_width_mm": None, "allow_removal": False,
           "infill": {"cell": "node", "density": 0.15, "skin_lines": 2}}
    assert OPT.run_params(prm)["infill"] == prm["infill"]
    assert "infill" not in OPT.run_params(dict(prm, infill=None))


def test_no_infill_design_says_why_in_one_line():
    """R10: infill asked, none on the sheet → one line with the optimizer's own reason; nothing when one came back."""
    run = types.SimpleNamespace(skipped=[{"chain": "Lattice infill", "reason": "infill", "text":
                                          "Lattice infill: not offered — walls thinner than 220 µm leave no room "
                                          "inside the skin"}], notes=[])
    prm = {"infill": {"cell": "node", "density": 0.15}}
    line, tip = OPT.infill_note(prm, [], run)
    assert line == "No lattice infill: walls thinner than 220 µm leave no room inside the skin" and len(line) <= 100
    assert "Walls thinner" in tip
    assert OPT.infill_note({}, [], run) is None                              # not asked: nothing said
    filled = types.SimpleNamespace(stack=types.SimpleNamespace(meta={"infill": {"density": 0.15}}))
    assert OPT.infill_note(prm, [filled], run) is None
    assert OPT.infill_note(prm, [], types.SimpleNamespace(skipped=[], notes=[]))[0].startswith("No lattice infill")


def test_subtitle_says_what_aj_is():
    """R16: "AJ" said in words once, in the sheet's subtitle (≤ 100 characters)."""
    assert "aerosol jet (AJ)" in OPT.SUBTITLE_SHORT and len(OPT.SUBTITLE_SHORT) <= 100


# --------------------------------------------------------------------------- #
# R06, R24, R27, R22 — the action bar and the header
# --------------------------------------------------------------------------- #
def test_these_are_my_values_sits_beside_slice(win):
    """R06: Slice waits for the three values — the box is right above it, with the values; ticking it enables Slice."""
    load(win, TILT30, confirm=False)
    bar = win.inspector.action
    assert bar.mine_w.isVisible() and not bar.mine.isChecked() and not bar.primary.isEnabled()
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert bar.mine.text() == "Arc Ø 30 µm · layer 2 µm · angle 40°"             # the box's label IS the values
    assert bar.mine.width() <= bar.width()
    bar.mine.click()
    settle(win)
    assert win.settings.confirm.isChecked() and bar.primary.isEnabled() and not bar.mine_w.isVisible()


def test_after_a_slice_export_takes_the_primary_slot(win):
    """R24: sliced and up to date → *Export…* (it opens Export); secondary while layers fail (Optimize leads)."""
    load(win, TILT30)
    slice_and_wait(win)
    g = win.slice_gate()
    assert g["enabled"] and g["text"] == "Export…" and g["action"] == "export"
    bar = win.inspector.action
    assert bar.primary.text() == "Export…" and bar.primary.isEnabled()
    assert bar.primary.property("role") == "secondary"                       # 199 of 200 layers fail
    win.primary()
    pump(0.2)
    assert win._export_sheet is not None and win._export_sheet.isVisible()


def test_header_chips_say_what_they_are(win):
    """R27: "Preset 300", "Ink: none"."""
    assert win.header.preset_btn.text().startswith("Preset ")
    assert win.ink_btn.text() == "Ink: none"


def test_one_empty_message_per_screen(win):
    """R22: no model — the workspace card says Open; the right panel and the action bar do not repeat it."""
    assert win.model is None
    assert not win.open_card.open_button.isVisible()
    assert not win.inspector.action.gate.isVisible()
    assert "Open a model first" in win.inspector.action.primary.toolTip()


# --------------------------------------------------------------------------- #
# R07, R19, R20 — Export
# --------------------------------------------------------------------------- #
def test_export_says_when_layers_fail():
    from ajslice.gui.export import BAND_COLUMNS, fail_line
    st = [types.SimpleNamespace(severity="fail")] * 3 + [types.SimpleNamespace(severity="ok")]
    assert fail_line(st) == "3 of 4 layers fail — they print as they are."
    assert fail_line([types.SimpleNamespace(severity="ok")]) is None and fail_line([]) is None
    heads = [h for _k, h, _t in BAND_COLUMNS]
    assert "Layers" in heads and not any(h.isupper() or " k" in h for h in heads)              # R20


def test_export_sheet_leads_with_the_fail_line(win):
    """R07: a failing design's Export opens on "N of M layers fail" with Optimize for AJ…; *Save…* is secondary."""
    load(win, TILT30)
    slice_and_wait(win)
    win.open_export()
    sh = win._export_sheet
    pump(0.2)
    assert sh.fail_banner.isVisible() and "layers fail" in sh.fail_banner._text.text()
    assert sh.r_lsp.btn.property("role") == "secondary"
    assert sh.b_optimize.isVisible()
    sh.b_optimize.click()
    pump(0.3)
    assert not sh.isVisible()


# --------------------------------------------------------------------------- #
# R13, R14 — Notes, Flags, Leaning parts (Qt-free adapters + the tabs)
# --------------------------------------------------------------------------- #
def test_notes_table_has_no_names_dates_or_identifiers():
    p = ProcessProfile.from_nozzle(300)
    rows = A.provenance_rows(p)
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert {r["label"] for r in rows} >= {"Arc diameter", "Layer height (est.)", "Critical angle", "Min trace",
                                         "Clearance", "Bead width"}
    for r in rows:
        assert not NAME_OR_DATE.search(r["label"] + " " + r["value"] + " " + r["tip"]), r
        assert "um" not in r["value"].split() and r["tag"] and r["tip"]
    lh = next(r for r in rows if r["label"].startswith("Layer height"))
    assert lh["tag"] == "ASSUMED" and lh["value"] == "2 µm"
    assert next(r for r in rows if r["label"] == "Critical angle")["value"] == "40°"
    assert A.status_source_text("SliceResult.layer_status()") == "Layer status: the slicer's own check of every layer."


def test_notes_tab_shows_the_table_not_the_raw_lines(win):
    load(win, TILT30)
    slice_and_wait(win)
    notes = win.inspector.notes
    # 2026-12-13 (1.9): the provenance names the maintainer as a value's source, no person by name
    assert not notes.prov.isVisible() and "maintainer" in notes.prov.toPlainText()      # kept for the files, never shown
    texts = [w.text() for w in notes.prov_grid_w.findChildren(type(notes.source)) if w.text()]
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert "SETTING" in [t.upper() for t in texts] and "Arc diameter" in texts
    assert not any(NAME_OR_DATE.search(t) for t in texts)
    assert "SliceResult" not in notes.source.text()


def test_flags_group_by_run_of_layers():
    rows = [dict(severity="FAIL", code="ANGLE", k=k, message=f"P000: 30.0° < critical 40° at k={k} (lean)",
                 x_um=1.0, y_um=2.0, features="P000") for k in range(1, 200)]
    rows.append(dict(severity="FAIL", code="OVERHANG", k=66, message="mesh overhang [ASSUMED]", x_um=None,
                     y_um=None, features=""))
    g = A.group_flag_rows(rows)
    assert len(g) == 2
    assert g[0]["layers"] == "1–199" and g[0]["n"] == 199 and g[0]["k"] == 1 and g[0]["what"] == "Column lean"
    assert "k=" not in g[0]["message"] and "[ASSUMED]" not in g[1]["message"]
    assert A.group_flag_rows([dict(rows[0]), dict(rows[2])])[1]["layers"] == "3"     # a gap: its own row


def test_flags_tab_and_leaning_parts_read_plainly(win):
    load(win, TILT30)
    slice_and_wait(win)
    ins = win.inspector
    flags = ins.flags
    heads = [flags.model.headerData(i, __import__("PySide6.QtCore").QtCore.Qt.Orientation.Horizontal)
             for i in range(flags.model.columnCount())]
    assert heads[:4] == ["Severity", "What", "Layers", "Details"]
    assert flags.model.rowCount() < 10 and "rows" in flags.count.text()           # 200 flags → a few rows
    assert ins.tabs.tabText(2) == "Leaning parts"
    lean_heads = [ins.lean.model.headerData(i, __import__("PySide6.QtCore").QtCore.Qt.Orientation.Horizontal)
                  for i in range(ins.lean.model.columnCount())]
    assert lean_heads[:4] == ["Part", "Least lean (°)", "From layer", "To layer"]
    assert "[ASSUMED]" not in ins.lean.basis.text() and "atan" not in ins.lean.basis.text()


def test_lean_column_names():
    assert A.lean_column_name("k_start") == "From layer"
    assert A.lean_column_name("tip_drift_um") == "Tip drift (µm)"
    assert A.lean_column_name("some_angle_deg") == "Some angle (°)"


# --------------------------------------------------------------------------- #
# R15, R16, R28 — the model card
# --------------------------------------------------------------------------- #
def test_model_card_lengths_in_um_and_no_hash():
    from ajslice.gui.stl_panel import model_file_line, um3
    assert um3((0.8128, 0.06, 0.4)) == "812.8 × 60 × 400 µm"
    assert um3((20.0, 20.0, 1.0)) == "20,000 × 20,000 × 1,000 µm"
    m = types.SimpleNamespace(disp="part.stl", sha="e681dbac7407" + "0" * 52, path="/x/part.stl", unsaved=False)
    text, tip = model_file_line(m)
    assert text == "part.stl" and "sha256" not in text and "sha256 e681dbac7407" in tip


def test_suggestion_in_use_has_no_dead_button(win):
    """R28: one short line and no greyed button.  2026-12-12 (1.9): the model keeps its size as loaded and the
    program's estimate is one read-only line, with no *Use the suggestion* at all (row B2).  Was: the size became the
    suggestion on load and the line read "Suggested size in use"."""
    load(win, TILT30)
    mc = win.model_card
    assert mc.size_src == "loaded" and not mc.from_suggestion()
    assert not hasattr(mc, "use_sugg") and mc.sugg._text.text().startswith("<b>Tartnik estimate:</b>")


# --------------------------------------------------------------------------- #
# R08, R09, R19 — records, coupon, presets
# --------------------------------------------------------------------------- #
def test_records_form_waits_for_its_folder(win, tmp_path):
    from ajslice import records as R
    sh = win.open_log()
    sh._registry = lambda: None
    sh._sync_registry()
    assert not sh.form_w.isEnabled()
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "prints.csv").write_text(",".join(R.PRINTS_HEADER) + "\n", encoding="utf-8")
    sh._registry = lambda: str(reg)
    sh._sync_registry()
    assert sh.form_w.isEnabled()
    from PySide6.QtGui import QFontMetrics
    pump(0.1)
    for k, f in [*sh.fields.items(), ("notes", sh.note)]:                    # R19: every hint fits its field
        if hasattr(f, "placeholderText") and f.placeholderText() and f.isVisible():
            assert QFontMetrics(f.font()).horizontalAdvance(f.placeholderText()) <= f.width() - 12, k


def test_coupon_files_appear_after_generate(win):
    """R09: *Save sheet… / Save map…* are offered once the coupon exists (one-line caption before)."""
    win.set_source("param")
    sc = win.struct_card
    sc._kind_picked("coupon")
    pump(0.1)
    assert not sc.cp_files_row.isVisible() and len(sc.cp_caption.text()) <= 60
    sc.set_coupon({"n": 3, "name": "C", "map": b"", "sheet": b"a,b\n"})
    pump(0.05)
    assert sc.cp_files_row.isVisible() and sc.b_sheet.isEnabled()


# --------------------------------------------------------------------------- #
# R30 — contrast
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_captions_and_disabled_text_one_step_up_still_aa(theme):
    p = T.palette(theme)
    for t, b in T.TEXT_PAIRS:
        assert T.contrast(p[t], p[b]) >= 4.5, (theme, t, b)
    old = {"dark": ("#9095A0", "#5E6168"), "light": ("#5F656E", "#A3A8AF")}[theme]
    assert T.contrast(p["text_muted"], p["surface_2"]) > T.contrast(old[0], p["surface_2"])
    assert T.contrast(p["text_disabled"], p["surface_2"]) > T.contrast(old[1], p["surface_2"])
    assert T.contrast(p["text_disabled"], p["surface_2"]) < T.contrast(p["text_muted"], p["surface_2"])  # still grey
