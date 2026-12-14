"""
v1.6 — app text and layout for lab-mates (docs/qa/REVIEW_REPORT_v2.md §5 and §10.2, items G1–G16;
2026-11-10).

* "k" is "layer" on screen; ASSUMED / VERIFY badges carry a plain tooltip (what is assumed, what would check it);
* the first screen and the file dialogs do not offer 3MF, and opening one says "3MF is not supported yet: export an STL";
* G1 one size line when the size asked already prints as designed · G2 the infill fields narrow, shown with a lattice ·
  G3 the Flags rows in plain sentences, the rule's string under Details, one count · G5 Watch it print outlined ·
  G6 the other process values folded · G7 the electrode block with an ink only · G8 the share with its noun ·
  G9 the light theme's WARN indicators at 3 : 1 · G10 the no-redesign outcome first · G12 captions to read at 12 px ·
  G13 a small 3D view labels its height only · G14 layer, not k · G15 the print bar wraps · G16 toasts fit the
  inspector column.

Every model here is SYNTHETIC (built here or `fixtures/`); no third-party model is read.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib.util
import os
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from .test_v13_size import FLAT, open_with, p300, pump, qapp, sheet, wait  # noqa: F401,E402  (fixtures)

REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# 3MF
# --------------------------------------------------------------------------- #
def test_3mf_is_not_offered_and_opening_one_says_so(qapp, tmp_path):
    from ajslice.gui import batch_dialog, window
    from ajslice.gui.workspace import EmptyState
    assert "3mf" not in window.MESH_FILTER.lower() and "*.stl" in window.MESH_FILTER
    assert "3mf" not in batch_dialog.MESH_FILTER.lower() and "*.stl" in batch_dialog.MESH_FILTER
    es = EmptyState()
    for k in ("stl", "param"):
        es.set_kind(k)
        assert "3MF" not in es.text.text() and "3MF" not in es.open_btn.toolTip()
    said = []
    host = types.SimpleNamespace(toast=lambda sev, text, *a, **kw: said.append((sev, text)),
                                 confirm_unsaved=lambda *_a: pytest.fail("a 3MF must not get this far"))
    f = tmp_path / "part.3mf"
    f.write_bytes(b"PK\x03\x04")
    window.MainWindow.open_model(host, str(f))
    assert said == [("warn", "part.3mf: 3MF is not supported yet: export an STL")]


# --------------------------------------------------------------------------- #
# "k" becomes "layer" (G14)
# --------------------------------------------------------------------------- #
def test_the_screen_says_layer_not_k():
    from ajslice.gui import adapters as A
    from ajslice.gui.inspector import RANGE_COLUMNS
    assert A.layer_words("k 0–49") == "Layers 0–49"
    assert A.layer_words("Where: k 7") == "Where: layer 7"
    assert A.layer_words("k 3, 7–9 and 2 more ranges") == "Layers 3, 7–9 and 2 more ranges"
    assert A.layer_words("P000: 30.0° < critical 40° at k=12") == "P000: 30.0° < critical 40° at layer 12"
    assert A.layer_words("ok 3 · pk 5 · 1.5k 3") == "ok 3 · pk 5 · 1.5k 3"           # not a layer: untouched
    assert A.ui_marks("k 120–184 (65 layers) (ours)") == "Layers 120–184 (65 layers) (est.)"
    assert [h for _k, h, _t in RANGE_COLUMNS] == ["", "Layers", "How many", "Height (µm)", "Kind"]


def test_the_navigator_says_layer_and_kinds_in_words(qapp):
    from ajslice.gui import viewdata as VD
    pd = types.SimpleNamespace(sev=["ok", "warn", "fail", "fail"], codes=[[], ["GAP"], ["ANGLE"], ["SUPPORT"]],
                               clamp=lambda k: max(0, min(3, int(k))))
    txt = VD.PlanData.bin_text(pd, 1, 3)
    assert txt.startswith("Layers 1–3 · ") and "FAIL" in txt and "ANGLE" not in txt and "column lean" in txt
    assert VD.PlanData.bin_text(pd, 2, 2).startswith("Layer 2 · ")


# --------------------------------------------------------------------------- #
# ASSUMED / VERIFY badges (review §5)
# --------------------------------------------------------------------------- #
def test_every_assumed_and_verify_badge_says_what_and_what_checks_it(qapp):
    from ajslice.gui.widgets import ParamRow, TagLabel, badge_tip, label, set_line
    t = TagLabel("ASSUMED", "assumed", "[ASSUMED] layer height estimate")
    tip = t.toolTip()
    assert tip.startswith("Assumed:") and "Layer height estimate" in tip and "What would check it" in tip
    assert "calibration coupon" in tip and "[ASSUMED]" not in tip
    v = TagLabel("VERIFY", "verify", "Copy passes select by layer across the drawing")
    assert v.toolTip().startswith("Check this:") and "VMTools" in v.toolTip()
    t.set_tag("ASSUMED", "assumed")                          # no caller text: still a plain tooltip
    assert t.toolTip().startswith("Assumed:") and "What would check it" in t.toolTip()
    assert TagLabel("preset", "preset", "From the preset table.").toolTip() == "From the preset table."
    assert badge_tip("measured") == ""
    lb, badge = label("", "caption"), TagLabel("", "assumed")
    set_line(lb, "used: 1.491 µm/px (rough: D8 = its expected ~510 µm [ASSUMED])", badge)
    assert badge.toolTip().startswith("Assumed:") and "510 µm" in badge.toolTip()
    from ajslice.gui.widgets import NumberField
    row = ParamRow("critical_angle_deg", "Critical angle", NumberField(minimum=1.0, maximum=90.0))
    row.set_tags([("ASSUMED", "assumed")], "[ASSUMED] user value")
    assert "Critical angle" in row.tag.toolTip() and "leaning pillars" in row.tag.toolTip()


@pytest.mark.parametrize("preset", [300, "300-LFP", "300-NMC"])          # (the numeric preset is keyed by its int)
def test_the_notes_badges_name_their_value(preset):
    from ajslice.gui import adapters as A
    from ajslice.gui.widgets import badge_tip
    from ajslice.model import ProcessProfile
    rows = A.provenance_rows(ProcessProfile.from_nozzle(preset))
    marked = [r for r in rows if r["tag"] in ("ASSUMED", "VERIFY")]
    assert marked                                            # the layer height is always an estimate
    for r in marked:
        tip = badge_tip(r["tag"], r["tip"])
        assert r["label"] in tip and r["value"] in tip and "What would check it" in tip


def test_the_presets_page_badge_cell_says_what_checks_it():
    from ajslice.gui.presets_page import source_cells
    c = source_cells("kind", "assumed", "[ASSUMED] user estimate; pillar-style prints at ~30 um (ours)")
    assert c["kind"] == "ASSUMED" and c["_tip_kind"].startswith("Assumed:") and "What would check it" in c["_tip_kind"]
    assert "~30 µm" in c["_tip_kind"] and "(est.)" in c["_tip_kind"] and "(ours)" not in c["_tip_kind"]


# --------------------------------------------------------------------------- #
# G3 — the Flags tab
# --------------------------------------------------------------------------- #
def _flag_rows():
    rows = [dict(severity="FAIL", code="ANGLE", k=k, message=f"P000: 30.0° < critical 40° at k={k} (lean)",
                 x_um=1.0, y_um=2.0, features="P000") for k in range(1, 200)]
    rows.append(dict(severity="WARN", code="GAP", k=66, message="gap 12 µm < 60 µm [ASSUMED]", x_um=None,
                     y_um=None, features=""))
    return rows


def test_a_flag_row_is_the_plain_sentence_and_the_rule_is_its_details():
    from ajslice.gui import adapters as A
    g = A.group_flag_rows(_flag_rows())
    assert g[0]["sentence"] == "A column leans further than the ink can stack."
    assert g[0]["lead"] == "Layers 1–199 · A column leans further than the ink can stack."
    assert "Details: P000: 30.0° < critical 40°" in g[0]["_tip_sentence"] and "k=" not in g[0]["_tip_sentence"]
    assert g[1]["sentence"] == "The pattern is finer than one printed line at this size."
    assert g[0]["what"] == "Column lean" and g[0]["n"] == 199                      # (the v1.4 keys stay)
    legend = A.code_legend_words(["ANGLE", "SUPPORT", "NEW_CODE"])
    assert legend[0].startswith("Column lean — ") and not any(c in " ".join(legend) for c in ("ANGLE", "SUPPORT"))


def test_the_flags_tab_reads_plainly_with_one_count(qapp):
    from PySide6.QtCore import Qt
    from ajslice.gui.inspector import FlagsTab
    from ajslice.model import Flag, Severity
    flags = [Flag(Severity.FAIL, "ANGLE", f"P000: 30.0° < critical 40° at k={k} (lean)", k=k) for k in range(1, 40)]
    flags += [Flag(Severity.WARN, "GAP", "gap 12 µm < 60 µm", k=66)]
    tab = FlagsTab()
    tab.resize(420, 600)
    tab.show()
    tab.set_flags(flags)
    pump(0.1)
    assert tab.count.text().startswith("2 rows") and "flags" not in tab.count.text()
    heads = [tab.model.headerData(i, Qt.Orientation.Horizontal) for i in range(4)]
    assert heads == ["Severity", "What", "Layers", "Details"]
    t = tab.table
    assert t.width() < 560 and not t.horizontalHeader().isVisible()      # narrow: a list, no header row over it
    ix = t.model().index(0, 3)
    assert t.itemDelegateForColumn(3).prefix_only
    assert "Details:" in t.model().data(ix, Qt.ItemDataRole.ToolTipRole)
    assert not any("ANGLE" in a.text() or "GAP" in a.text() for a in tab.codes_menu.actions())
    tab.resize(900, 600)
    pump(0.1)
    assert t.horizontalHeader().isVisible() and not t.isColumnHidden(1)
    tab.close()
    tab.deleteLater()
    pump(0.05)


# --------------------------------------------------------------------------- #
# G8 — the model card's share with its noun
# --------------------------------------------------------------------------- #
def test_the_flat_share_has_its_noun():
    from ajslice.gui.stl_panel import flat_share_text, pct_text
    assert flat_share_text(0.1454, 40) == "15 % of the surface is too flat to print (below 40°)"
    assert flat_share_text(0.004, 55) == "0.4 % of the surface is too flat to print (below 55°)"
    assert flat_share_text(0.0, 69.1) == "no part of the surface is too flat to print (below 69.1°)"
    assert pct_text(1.0) == "100 %"


# --------------------------------------------------------------------------- #
# G2 — Lattice infill
# --------------------------------------------------------------------------- #
def test_the_infill_fields_are_narrow_and_shown_with_a_lattice(qapp):
    from ajslice.gui.infill_controls import FIELD_W, InfillControls
    w = InfillControls()
    w.resize(800, 200)
    w.show()
    pump(0.05)
    assert not w.fields.isVisible() and w.value() is None
    w.cell.set_current("diamond", emit=True)
    pump(0.05)
    assert w.fields.isVisible() and w.density.width() == FIELD_W == w.skin.width() <= 130
    w.cell.set_current("off", emit=True)
    pump(0.05)
    assert not w.fields.isVisible()
    w.close()


# --------------------------------------------------------------------------- #
# G6 — Settings: the preset and the three values, the rest folded
# --------------------------------------------------------------------------- #
def test_settings_show_the_three_values_and_fold_the_rest(qapp):
    from ajslice.gui.settings import SettingsPanel
    sp = SettingsPanel()
    sp.resize(320, 900)
    sp.show()                                   # it folds once laid out: every row has its place when opened
    pump(0.2)
    g = sp.groups()
    assert not g["process_more"].expanded() and g["process_more"].header_button().text() == "MORE PROCESS VALUES"
    proc = g["process"].body
    for f in ("arc_diameter_um", "layer_height_um", "critical_angle_deg"):
        assert proc.indexOf(sp._rows[f]) >= 0
    more = g["process_more"].body
    for f in ("min_trace_um", "clearance_um", "scan_speed_mm_s", "shutter_cycle_s", "focus_ratio", "passes"):
        assert more.indexOf(sp._rows[f]) >= 0 and proc.indexOf(sp._rows[f]) < 0
    sp.search.setText("clearance")
    assert g["process_more"].expanded()
    sp.search.setText("")
    assert not g["process_more"].expanded()
    r = sp.rows()["shutter_cycle_s"]
    assert r.tag.geometry().top() >= r.label.geometry().bottom()            # laid out before it folded
    sp.close()
    sp.deleteLater()
    pump(0.05)


# --------------------------------------------------------------------------- #
# G12 — captions to read are 12 px
# --------------------------------------------------------------------------- #
def test_a_caption_to_read_is_12_px(qapp):
    from ajslice.gui import style as S
    from ajslice.gui.widgets import label, must_read
    lb = must_read(label("Still from the preset — a slice waits for this.", "caption"))
    assert lb.property("need") == "true"
    assert 'QLabel[role="caption"][need="true"] { font-size: 12px; }' in S.qss("dark")


# --------------------------------------------------------------------------- #
# G1 / G10 — the optimizer sheet
# --------------------------------------------------------------------------- #
def test_one_line_when_the_size_asked_already_prints_as_designed(sheet, monkeypatch):
    from .test_v15_sizes import install_designs
    install_designs(monkeypatch)
    open_with(sheet, {"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh = sheet
    sh.start()
    assert wait(lambda: sh.job is None and sh._sizes is not None and not sh._sizes["searching"], 60)
    assert sh._sizes["search"]["same"]
    assert not sh.size_pick.isVisibleTo(sh) and sh.size_line.text().startswith("Every bar and gap is wide enough "
                                                                                  "at this size")


def test_the_no_redesign_outcome_leads_the_sheet(sheet):
    sh = sheet
    lay = sh.reason.parentWidget().layout()
    assert lay.indexOf(sh.empty) == lay.indexOf(sh.reason) + 1                      # above the settings
    assert lay.indexOf(sh.empty) < lay.indexOf(sh.intent)


def test_the_electrode_block_shows_with_an_ink_only(qapp):
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.optimizer import OptimizerSheet
    card = QWidget()
    card.show()
    pane = types.SimpleNamespace(candidate=None, electrode=card)
    host = types.SimpleNamespace(_ink=lambda: {}, panes=[pane], _run_prof=None, profile=lambda: (None, None),
                                 bg=None)
    OptimizerSheet.refresh_electrode(host)
    assert card.isHidden()
    host._ink = lambda: {"dried_density_g_cm3": 3.6}
    OptimizerSheet.refresh_electrode(host)
    assert not card.isHidden()
    host._ink = lambda: {"name": "only a name"}
    OptimizerSheet.refresh_electrode(host)
    assert card.isHidden()


# --------------------------------------------------------------------------- #
# G13 — a compare pane's small view
# --------------------------------------------------------------------------- #
def test_a_compare_pane_says_its_size_in_its_text(qapp):
    import trimesh
    from ajslice.gui import viewdata as VD
    from ajslice.gui.optimizer import CandidatePane
    md = VD.model_data(trimesh.creation.box(extents=(0.2143, 0.2143, 0.15)), None, 1.0, "original")
    pane = CandidatePane("Before", md=md, gl=False)
    assert pane.size_text.text() == "214.3 × 214.3 µm, 150.0 µm tall" and not pane.size_text.isHidden()


# --------------------------------------------------------------------------- #
# G15 — the print bar wraps
# --------------------------------------------------------------------------- #
def test_the_print_bar_wraps_rather_than_overlap(qapp):
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.workspace import PrintBar
    host = QWidget()
    host.resize(1400, 400)
    ws = types.SimpleNamespace(theme="dark")
    bar = PrintBar(ws, host)
    host.show()
    bar.show()
    bar.readout.setText("12 / 340")
    need = bar.one_row_width()
    bar.fit(need + 40)
    pump(0.05)
    assert not bar._wrapped and bar._row1.indexOf(bar.readout) >= 0
    one_h = bar.height()
    bar.fit(need - 60)
    pump(0.05)
    assert bar._wrapped and bar._row2.indexOf(bar.readout) >= 0 and bar._row2.indexOf(bar.stop) >= 0
    assert bar.height() > one_h and bar.width() == need - 60
    ro, st = bar.readout.geometry(), bar.video.geometry()
    assert not ro.intersects(st)                                       # the counter sits under nothing
    bar.fit(need + 40)
    pump(0.05)
    assert not bar._wrapped and bar._row2.count() == 0
    host.close()


# --------------------------------------------------------------------------- #
# G16 — toasts fit the inspector column
# --------------------------------------------------------------------------- #
def test_a_toast_fits_a_narrow_column(qapp):
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.widgets import Toast, ToastHost
    root = QWidget()
    root.resize(1440, 900)
    col = QRect(1080, 40, 360, 700)
    host = ToastHost(root, region=lambda: col)
    root.show()
    t = host.show_toast("ok", "Saved 4 file(s) to /tmp/" + "a_long_folder/" * 6 + "run")
    pump(0.1)
    assert t.width() == 344 < Toast.WIDTH and col.contains(host.geometry())
    # a path is elided by whole folder names, its first folder kept — never a folder name cut mid-word
    shown = t.text.text().replace("\u2060", "")
    parts = shown.split(" to ", 1)[1].split("/")
    assert parts[:2] == ["", "tmp"] and "…" in parts and all(x == "…" or "…" not in x for x in parts[:-1])
    long = host.show_toast("ok", "Saved to /very/long/folder/" + "x" * 80 + "/run_2026-10-30_final")
    assert long.text.text().replace("\u2060", "").endswith("/…/run_2026-10-30_final")
    root.close()


# --------------------------------------------------------------------------- #
# G5 / G9 — one filled button; WARN on the light theme
# --------------------------------------------------------------------------- #
def test_watch_it_print_is_outlined():
    from ajslice.gui.workspace import workspace_qss
    q = workspace_qss("dark")
    rule = q[q.index("QToolButton#wsWatch {"):].split("}", 1)[0]
    assert "background: transparent" in rule


def test_the_light_themes_warn_indicators_reach_3_to_1():
    from ajslice.gui import tokens as T
    from ajslice.gui.navigator import WARN_ON_LIGHT
    spec = importlib.util.spec_from_file_location("ui_contrast_check", REPO / "docs" / "ui_contrast_check.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    L = T.LIGHT
    for bg in ("surface_1", "surface_2", "surface_3"):
        assert cc.cr(WARN_ON_LIGHT(L)[:7], L[bg][:7]) >= 3.0                  # the strip's WARN cells (ours)
        assert cc.cr(L["warn_text"][:7], L[bg][:7]) >= 4.5                    # WARN text, the status bar's icon


def test_a_batch_folder_leaves_a_3mf_out_and_says_so(tmp_path):
    """v1.6 (merge of, 2026-11-10): adding a folder to a batch no longer picks up a .3mf (no reader is
    shipped); the folder's notes say so with the app's own sentence, and the other meshes still run."""
    from ajslice import batch as B
    d = tmp_path / "m"
    d.mkdir()
    (d / "a.stl").write_bytes(b"solid a\nendsolid a\n")
    (d / "b.3mf").write_bytes(b"PK\x03\x04")
    inputs, notes = B.collect_inputs([d])
    assert [i.name for i in inputs] == ["a.stl"]
    assert notes == ["b.3mf: 3MF is not supported yet: export an STL"]
    assert ".3mf" not in B.MESH_SUFFIXES and B.NO_3MF_TEXT == window_no_3mf_text()


def window_no_3mf_text() -> str:
    from ajslice.gui import window
    return window.NO_3MF_TEXT
