"""
Blind QA (v0.8 desktop app) — integrity of what is shown (README *Markers and "(ours)"*, *The inputs you give*,
*Fill edges and the shutter-time baseline*; brief: µm for user lengths, ° from the substrate, "(ours)" on ajslice's
numbers, provenance tags on preset values, status always icon + word + colour).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import re

import pytest

pytest.importorskip("PySide6")

from ajslice.tests.blind.test_v08_gui_common import (TILT30, click_slice, load, pump, settle, visible_text,  # noqa
                                                     win)  # noqa: F401  (fixture)

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_v08_gui_common.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def _tags(win, field: str) -> list[str]:
    from ajslice.gui.widgets import TagLabel
    row = win.settings.rows()[field]
    return [t.text() for t in row.findChildren(TagLabel) if t.isVisibleTo(row)]


def test_shutter_time_is_an_assumed_baseline(win):
    row = win.settings.rows()["shutter_cycle_s"]
    assert row.field.value() == pytest.approx(0.2)
    assert any("ASSUMED" in t.upper() for t in _tags(win, "shutter_cycle_s")), _tags(win, "shutter_cycle_s")


def test_preset_values_carry_their_provenance(win):
    from ajslice.ui import _helpers as H
    assert any(t.lower() == "preset" for t in _tags(win, "min_trace_um"))
    assert any("VERIFY" in t.upper() for t in _tags(win, "scan_speed_mm_s"))
    win.settings.confirm.setChecked(True)
    pump(0.05)
    assert any(t.lower() == "yours" for t in _tags(win, "arc_diameter_um"))
    nmc = next(n for n in H.nozzle_options() if str(n) == "300-NMC")
    win.settings.set_nozzle(nmc)
    pump(0.05)
    assert not win.settings.confirm.isChecked()                     # a new preset: confirm again
    assert win.header.preset_tag.isVisible() and win.header.preset_tag.text() == "measured"


def test_status_is_icon_word_and_colour(win):
    load(win, TILT30)
    click_slice(win)
    chip = win.inspector.verdict.chip
    assert chip._word.text().upper() == "FAIL"
    assert chip._icon.pixmap() is not None and not chip._icon.pixmap().isNull()
    lchip = win.inspector.layer.chip
    assert lchip._word.text().upper() in ("OK", "WARN", "FAIL")
    for sev, b in win.statusbar_w.counts.items():
        assert sev in b.text() and not b.icon().isNull()


def test_lengths_in_micrometres_and_our_numbers_marked(win):
    load(win, TILT30)
    click_slice(win)
    assert win.statusbar_w.extents.text().endswith("µm")
    # v1.2 (2026-11-05): the app marks its own estimates "(est.)" (written files keep "(ours)")
    assert "(est.)" in win.statusbar_w.time.text()
    # v1.2 (2026-11-05): the counts say whose they are in words ("counted by Tartnik"; was "all ours")
    assert "counted by Tartnik" in win.inspector.verdict.counts.text()
    assert "Est. " in win.inspector.verdict.time_line.text() and "[ASSUMED" in win.inspector.verdict.time_line.text()
    assert re.search(r"z = [\d.,]+ µm", win.ws.nav.readout.text())
    assert "µm" in win.inspector.layer.sub.text()
    crit = visible_text(win.model_card) + win.model_card.folded.text()
    assert "40°" in crit                                               # ° from the substrate


def test_print_time_tile_is_the_summary_total(win):
    load(win, TILT30)
    click_slice(win)
    pt = win.ps.summary["print_time"]
    total = pt.get("total_text") or pt.get("text")
    tile = next(t for t in win.inspector.verdict.tiles if "PRINT TIME" in visible_text(t).upper())
    value = [l for l in visible_text(tile).split() if l.startswith("~")][0]
    assert total.startswith(value), (total, value)
