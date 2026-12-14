"""
The growth range per feature type in the app: the *Fit a measured preset* card and the *Calibrate from images* page
show one line per type (the fit's own lines), and the Presets page takes a fitted preset that carries the range in its
calibration record.  Synthetic sheets only (SYNTH_ fixtures).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from ajslice import calibration as CAL  # noqa: E402
from ajslice.gui import adapters as A  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401  (fixtures)

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_calibration_v160"
SHEET16 = FIX / "SYNTH_v16_coupon_sheet_300.csv"
PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]


def _texts(layout) -> list[str]:
    return [layout.itemAt(i).widget()._text.text() for i in range(layout.count())
            if layout.itemAt(i).widget() is not None and hasattr(layout.itemAt(i).widget(), "_text")]


@pytest.mark.parametrize("pre", PRESETS)
def test_the_presets_page_takes_a_fitted_preset_with_its_range(pre):
    from ajslice.gui.presets_page import validate_entry
    e = CAL.preset_table(CAL.fit(SHEET16), pre, preset_id="SYNTH-GR", when="2026-12-11")["presets"]["SYNTH-GR"]
    assert set(e["calibration"]["growth_range_um"]) == {"pillar", "wall", "pad"}
    validate_entry(e, "SYNTH-GR")


def test_the_images_page_fit_shows_one_line_per_type():
    from ajslice.gui.calib_page import fit_csv
    lines, err = fit_csv(SHEET16)
    assert err is None
    assert [ln for ln in lines if ln.startswith("growth range, ")] == CAL.fit(SHEET16).growth_range_lines()
    assert len(CAL.fit(SHEET16).growth_range_lines()) == 3


def test_the_fit_card_shows_the_range_and_saves_it(win):
    win.set_source("param")
    card = win.struct_card
    card.kind.set_current("coupon", emit=True)
    win.dialogs.opens.append(str(SHEET16))
    card.b_load.click()
    card.pid.setText("SYNTH-GR")
    card.b_fit.click()
    pump(0.05)
    res = CAL.fit(SHEET16.read_text(encoding="utf-8"))
    shown = _texts(card.fit_lines)
    for ln in res.growth_range_lines():
        assert A.esc(ln) in shown
    _lines, table_json, _pid = card.fit_result()
    rec = json.loads(table_json)["presets"]["SYNTH-GR"]["calibration"]["growth_range_um"]
    assert rec == {k: res.growth_range[k].record(f) for k, f in CAL.GROWTH_FIELDS}
