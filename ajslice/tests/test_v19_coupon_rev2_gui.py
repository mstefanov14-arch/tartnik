"""
Coupon revision 2 in the app: the coupon page's *Coupon revision* box (1 = today's coupon, the default; 2 = the new
rows), the coupon it makes, the fit card's lines for revision 2's rows (the short-stroke threshold, each row's growth,
the largest lean step that stood), and the *Calibrate from images* page's design for revision 2.  At preset 300-LFP
and at preset 300.  Every filled sheet is synthetic (values made in the test).
"""
from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("PySide6")

from ajslice import calibration as CAL  # noqa: E402
from ajslice.gui import adapters as A  # noqa: E402
from ajslice.gui import param_panel as PP  # noqa: E402
from ajslice.rules.constraints import run_all_checks  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401  (fixtures)

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]
CLI_WORDS = ("--", "ajslice", "gen coupon", "revision=", "CLI")


def _texts(layout) -> list[str]:
    return [layout.itemAt(i).widget()._text.text() for i in range(layout.count())
            if layout.itemAt(i).widget() is not None and hasattr(layout.itemAt(i).widget(), "_text")]


def _set_revision(card, rev: int) -> None:
    card.cp_revision.setCurrentIndex(card.cp_revision.findData(rev))
    pump(0.02)


def _filled_rev2_sheet(path, prof) -> None:
    """SYNTH: a revision 2 sheet filled with made-up values (strokes level from 300 µm, rows growing 3 / 3.6 µm per
    layer, steps up to 2.5 µm per layer standing)."""
    _plan, feats = CAL.coupon(prof, revision=2)
    rows = CAL.sheet_rows(feats)
    for r in rows:
        f, m, k = r["feature_id"], r["measure"], CAL.rev2_row(r["feature_id"], r["group"])
        if k == "C":
            r["measured"] = {"ends_level": "yes" if float(f[1:]) >= 300 else "no", "width": "120", "height": ""}[m]
        elif k == "X":
            row, st = CAL.step_id_parts(f)
            if m == "stands":
                r["measured"] = "yes" if st <= 2.5 else "no"
            elif m == "height" and st == 0:
                r["measured"] = f"{(3.0, 3.6)[row - 1] * 100:g}"
        if r["measured"]:
            r["notes"] = "SYNTHETIC: made up in the test, not a measurement"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAL.SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_the_revision_box_is_plain_defaults_to_1_and_switches_the_ladders(win):
    card = win.struct_card
    win.set_source("param")
    card.kind.set_current("coupon", emit=True)
    try:
        box = card.cp_revision
        assert [box.itemData(i) for i in range(box.count())] == [1, 2] and box.currentData() == 1
        tips = [box.toolTip()] + [box.itemData(i, PP.Qt.ItemDataRole.ToolTipRole) for i in range(box.count())]
        tips += [box.itemText(i) for i in range(box.count())]
        for t in tips:
            assert t and "\n" not in t and len(t) <= 100 and not any(w in t for w in CLI_WORDS), t
        assert "revision" not in card.params()                       # revision 1 adds nothing to the page's values
        _set_revision(card, 2)
        assert card.cp_walls.text() == PP._j(CAL.REV2_WALL_LAYERS)
        assert card.cp_pillars.text() == PP._j(CAL.REV2_PILLAR_DROPS)
        assert not card.cp_angles.isEnabled() and card.params()["revision"] == 2
        _set_revision(card, 1)
        assert card.cp_walls.text() == PP._j(CAL.DEFAULTS["wall_layers"])
        assert card.cp_pillars.text() == PP._j(CAL.DEFAULTS["pillar_drops"]) and card.cp_angles.isEnabled()
        card.cp_walls.setText("15, 30")                                  # a typed ladder is kept
        _set_revision(card, 2)
        assert card.cp_walls.text() == "15, 30"
    finally:
        card.cp_walls.setText(PP._j(CAL.DEFAULTS["wall_layers"]))
        _set_revision(card, 1)


@pytest.mark.parametrize("pre", PRESETS)
def test_revision_2_makes_the_new_coupon_and_its_fit_shows_the_new_results(win, pre, tmp_path):
    card = win.struct_card
    win.settings.set_nozzle(pre)
    win.set_source("param")
    card.kind.set_current("coupon", emit=True)
    _set_revision(card, 2)
    try:
        pump(0.02)
        win.generate()
        settle(win)
        prof = win.settings.state().prof
        plan, feats = CAL.coupon(prof, name="Calibration_Coupon", revision=2, wall_layers=CAL.REV2_WALL_LAYERS,
                                 pillar_drops=CAL.REV2_PILLAR_DROPS, pad_layers=CAL.DEFAULTS["pad_layers"],
                                 gap_um=CAL.DEFAULTS["gap_um"], pitch_um=CAL.DEFAULTS["pitch_um"])
        run_all_checks(plan)
        assert H.plan_to_json(win.ps.plan) == H.plan_to_json(plan)
        assert card.coupon["csv"] == CAL.sheet_csv(feats)
        assert "\nC100,wall," in card.coupon["csv"] and "\nX1s0,angle," in card.coupon["csv"]
        # the fit card: a filled revision 2 sheet → the new results in its lines, and in the saved preset
        sheet = tmp_path / "SYNTH_rev2_filled.csv"
        _filled_rev2_sheet(sheet, prof)
        win.dialogs.opens.append(str(sheet))
        card.b_load.click()
        card.pid.setText("SYNTH-R2")
        card.b_fit.click()
        pump(0.05)
        shown = "\n".join(_texts(card.fit_lines))
        assert A.esc("short strokes: the shortest whose ends stayed level (every longer one level) is 300 µm") in shown
        assert A.esc("lean steps, row 1: growth 3 µm per layer") in shown
        assert A.esc("lean steps, row 2: growth 3.6 µm per layer") in shown
        assert A.esc("largest lean step that stood (every smaller one stood): ") in shown
        _lines, table_json, _pid = card.fit_result()
        cal = json.loads(table_json)["presets"]["SYNTH-R2"]["calibration"]
        assert cal["short_stroke"]["threshold_um"] == 300 and set(cal["lean_steps"]["rows"]) == {"1", "2"}
        # the images page fits the same sheet to the same lines
        from ajslice.gui.calib_page import fit_csv
        lines, err = fit_csv(sheet)
        assert err is None and all(ln in lines for ln in CAL.fit(sheet).rev2_lines())
    finally:
        _set_revision(card, 1)


def test_the_images_page_offers_revision_2s_design_with_its_new_rows(win):
    sh = win.open_calib_images()
    if sh.ci is None:
        pytest.skip("the image calibration is not in this build")
    keys = [sh.design.itemData(i) for i in range(sh.design.count())]
    assert keys[:2] == ["auto", "auto2"] and "joint" in keys and "file" in keys
    sh.set_design("auto2")
    assert sh.design.currentData() == "auto2"
    ids = {f.id for f in sh.fm.features}
    assert {"C100", "C600", "X1s0", "X2s0"} <= ids
    rows = {(r["feature_id"], r["measure"]) for r in sh.fm.sheet_rows}
    assert ("C100", "ends_level") in rows and ("X1s0", "height") in rows
    sh.set_design("auto")
    assert not [f for f in sh.fm.features if CAL.rev2_row(f.id, f.group)]
