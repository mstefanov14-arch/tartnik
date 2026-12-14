"""Tartnik 1.9 (row A2a): the app draws each bead at the width of the stack under it — the 2D view's bead-width
overlay and caption, and the print playback's fallback order — at preset 300-LFP (a bead width table) and at preset
300 (one bead width).  With one bead width (no table, or a one-row table equal to it) every bead is drawn exactly as
before.  Every plan here is SYNTHETIC (a single-trace wall built in the test)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import dataclasses
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]


def _prof(preset: str, **kw):
    from ajslice.model import ProcessProfile
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0, **kw)
    return ProcessProfile.from_nozzle(preset, **kw)


def _one_value(p):
    return dataclasses.replace(p, line_width_by_layers={"1": float(p.line_width_mm) * 1000.0})


def _wall(p, n_layers: int):
    """A single-trace wall built directly: the same straight path on layers 0 … n − 1."""
    from ajslice.model import BuildPlan, PathFeature
    plan = BuildPlan(name=f"SYNTH_wall_{n_layers}", profile=p)
    for k in range(n_layers):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(0.0, 0.0), (0.6, 0.0)], bulges=[0.0, 0.0],
                                      closed=False, layer_name="PATH", id=f"wall_{k}"))
    return plan


def _top_width_um(plan) -> float:
    from ajslice.gui.viewdata import PlanData
    g = PlanData(plan).layer(plan.n_layers - 1)
    (w,) = {w for ws in g.path_w.values() for w in ws}
    return w


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_view_data_draws_a_tall_wall_wider(preset):
    p = _prof(preset)
    w10, w100 = _top_width_um(_wall(p, 10)), _top_width_um(_wall(p, 100))
    if preset == "300-LFP":
        assert w10 == pytest.approx(104.0) and w100 == pytest.approx(162.0)   # the table's widths (held past 50)
        assert w100 > w10 > float(p.line_width_mm) * 1000.0
    else:
        assert w10 == w100 == float(p.line_width_mm) * 1000.0
    for q in (_one_value(p),):                                              # one value: exactly as before
        assert _top_width_um(_wall(q, 10)) == _top_width_um(_wall(q, 100)) == float(q.line_width_mm) * 1000.0


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_playback_fallback_beads_match_the_view(preset):
    from ajslice.gui.playback import fallback_strokes
    from ajslice.gui.viewdata import PlanData
    for q in (_prof(preset), _one_value(_prof(preset))):
        plan = _wall(q, 30)
        pd = PlanData(plan)
        for k in (0, 9, 29):
            want = {w for ws in pd.layer(k).path_w.values() for w in ws}
            got = {s.width_um for s in fallback_strokes(pd, k) if s.kind == "path"}
            assert got == want
        if q.width_table() and len(q.width_table()) > 1:
            assert {s.width_um for s in fallback_strokes(pd, 29) if s.kind == "path"} != \
                {s.width_um for s in fallback_strokes(pd, 0) if s.kind == "path"}


@pytest.mark.parametrize("preset", PRESETS)
def test_layer_view_strokes_each_bead_at_its_width(preset):
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt
    from ajslice.gui.view2d import LayerView
    from ajslice.gui.viewdata import PlanData, fmt_um
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    p = _prof(preset)
    lw = float(p.line_width_mm) * 1000.0
    printed_line = f"paths at the {fmt_um(lw, 1)} printed line"
    lv = LayerView()
    try:
        lv.set_option("bead", True)

        def bead_pens(plan, k):
            lv.set_plan(PlanData(plan))
            lv.set_layer(k)
            caption = next(ln for ln in lv.caption.text().splitlines() if ln.startswith("bead width:"))
            return sorted(round(it.pen().widthF(), 6) for it in lv.group.childItems()
                          if isinstance(it, QtWidgets.QGraphicsPathItem) and not it.pen().isCosmetic()
                          and it.pen().style() != Qt.PenStyle.NoPen), caption

        pens0, cap0 = bead_pens(_wall(p, 100), 0)
        pens99, cap99 = bead_pens(_wall(p, 100), 99)
        assert pens0 == [round(lw, 6)]
        assert printed_line in cap0
        if preset == "300-LFP":
            assert pens99 == [round(p.line_width_at_um(100), 6)] and pens99[0] > lw
            assert "by stack height" in cap99 and "printed line" not in cap99
        else:
            assert pens99 == [round(lw, 6)] and cap99 == cap0
        pens1, cap1 = bead_pens(_wall(_one_value(p), 100), 99)
        assert pens1 == [round(lw, 6)] and printed_line in cap1
    finally:
        lv.close()
        lv.deleteLater()
        app.processEvents()
