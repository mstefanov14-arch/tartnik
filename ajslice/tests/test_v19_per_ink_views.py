"""1.9 (rows C2, C3): the inks' tool paths in the main views, and Split here on the layer slider.

* C2 — a multi-material result is shown in the main views run by run in print order (every layer of the first run,
  then the second, as the files print): each run in its ink's colour in Layer 2D, the build-up and the strip, a legend
  of the inks, the order in words; playback steps through one ink's layers before the next.
* C3 — Split here on a single-ink plan gives the layers above (or below) the one on screen to an ink: a Z band,
  coloured in the views with its legend at once, the same bands in the multi-material tool's typed segments,
  regenerated per ink in the background; undone like the window's other edits and saved in the project.
* A single-ink plan draws exactly as before.

Geometry: the synthetic fixtures `SYNTH_mm_gap` (two blocks side by side: two bodies) and `SYNTH_cyl_vertical_d60_h400`
(a tower); inks of presets 300 and 300-LFP.  The three values below are test inputs, not process values.  The manta
(third-party) runs only when AJSLICE_TEST_MODELS names its folder."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from ajslice.services import multimat as MM_SVC

REPO = Path(__file__).resolve().parents[2]
GAP = REPO / "fixtures" / "synthetic_mm" / "SYNTH_mm_gap.stl"
TOWER = REPO / "fixtures" / "synthetic" / "SYNTH_cyl_vertical_d60_h400.stl"
VALUES = {"critical_angle_deg": 40.0, "arc_diameter_um": 30.0, "layer_height_um": 2.0}      # test inputs


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def two_inks():
    """Two bodies, two inks: body 1 in 300-LFP, body 2 in 300 (by body)."""
    return MM_SVC.slice_by_body(GAP, "1:300-LFP,2:300", None, name="SYNTH_gap", workers=1, values=VALUES)


def _pens(view, z: float = 10.0) -> set:
    """The colours ('#RRGGBB') of the deposits Layer 2D draws (its items at depth z)."""
    return {it.pen().color().name().upper() for it in view.group.childItems() if it.zValue() == z}


# --------------------------------------------------------------------------------------------- C2: the data
def test_two_bodies_two_inks_in_print_order(two_inks):
    from ajslice.gui import inkplan as IP
    from ajslice.gui import viewdata as VD
    pd = IP.build_view(two_inks)
    ink = pd.ink
    assert [(r.index, r.ink, r.bodies, r.k0, r.n) for r in ink.runs] == [(1, "300-LFP", (1,), 0, 20),
                                                                       (2, "300", (2,), 20, 20)]
    assert ink.order_line() == ("Ink A (300-LFP) prints first, 20 layers (body 1); then ink B (300), 20 layers "
                                "(body 2).")
    assert pd.n == 40 and [ink.run_index(k) for k in (0, 19, 20, 39)] == [0, 0, 1, 1]
    # every displayed layer is its run's own layer: body 1 left of the axis, body 2 right of it, each at its height
    for k in range(pd.n):
        r = ink.run_at(k)
        own = r.plan
        x_own = [x for c in own.columns for (kk, x, _y) in c.centers if kk == k - r.k0]
        x_shown = [x / 1000.0 for (x, _y, _r, _st) in pd.layer(k).discs]
        assert x_shown == pytest.approx(x_own) and x_shown
        assert (x_shown[0] < 0) == (r.index == 1)
        assert pd.z_um(k) == pytest.approx(r.z0_um + float(own.layers[k - r.k0].z_mm) * 1000.0)
    # two colours, one per ink, theme-correct; the build-up colours each layer by its ink and stands it at its height
    for theme in ("dark", "light"):
        c = VD.view_colors(theme)
        a, b = ink.palette(c)
        assert a != b and ink.color_at(3, c) == a and ink.color_at(23, c) == b
        bb = pd.buildup()
        cols = bb.colors(1, c)
        v, lay, _ = bb.buffer(1)
        for k, want in ((10, a), (30, b)):
            got = cols[lay == k][:, :3].mean(axis=0)
            other = b if want == a else a
            from ajslice.gui import tokens as T
            d_want = np.abs(got - np.array(T.rgbaf(want)[:3])).sum()
            d_other = np.abs(got - np.array(T.rgbaf(other)[:3])).sum()
            assert d_want < d_other
    assert bb.data.z_layer_um[20] == pytest.approx(ink.runs[1].z0_um)         # run 2 restarts at its own bottom
    assert VD.layer_z_um(bb.data, 25) == pytest.approx(5 * 2.0)
    assert np.allclose(bb.buffer(1)[0][lay == 25][:, 2], 5 * 2.0)


def test_layer_2d_draws_each_run_in_its_ink_with_a_legend(qapp, two_inks):
    from ajslice.gui import inkplan as IP
    from ajslice.gui.view2d import LayerView
    pd = IP.build_view(two_inks)
    view = LayerView()
    view.resize(800, 700)
    try:
        view.set_plan(pd)
        a, b = pd.ink.palette(view.colors)
        view.set_layer(5)
        assert _pens(view) == {a.upper()}
        leg = [e[2] for e in view._legend_entries(pd.layer(5))]
        assert leg[:2] == ["ink A (300-LFP) — this layer", "ink B (300)"]
        assert not any("pillar Arc ✓ ok" in t for t in leg)
        cap = view.caption.plain_lines()
        assert "ink A (300-LFP) · run 1 of 2, its layer 5" in cap and pd.ink.order_line() in cap
        view.set_layer(25)
        assert _pens(view) == {b.upper()}
        assert [e[2] for e in view._legend_entries(pd.layer(25))][:2] == ["ink A (300-LFP)", "ink B (300) — this layer"]
        view.set_theme("light")                           # the inks re-tint with the theme
        la, lb = pd.ink.palette(view.colors)
        assert (la, lb) != (a, b) and _pens(view) == {lb.upper()}
    finally:
        view.close()


def test_the_build_up_names_the_inks(qapp, two_inks):
    """The build-up's own text (no OpenGL here: its data, caption and legend, not its pixels)."""
    from ajslice.gui import inkplan as IP
    from ajslice.gui import view3d as V3
    pd = IP.build_view(two_inks)
    bv = V3.make_buildup_view(None)
    try:
        bv.set_plan(pd)
        bv.set_layer(25, force=True)
        a, b = pd.ink.palette(bv.colors)
        from ajslice.gui import tokens as T
        assert tuple(bv._cur_col) == tuple(T.rgbaf(b, 1.0))
        leg = [e[2] for e in bv.legend.entries]
        assert leg[1:3] == ["ink A (300-LFP)", "ink B (300) — this layer"]
        assert not any("printable layers below" in t for t in leg)
        cap = bv.caption.plain_lines()
        assert "ink B (300) · run 2 of 2, its layer 5" in cap and pd.ink.order_line() in cap
    finally:
        bv.close()


def test_playback_runs_ink_by_ink(qapp, two_inks):
    """Play steps through every layer of ink A's run before ink B's; the strip and the read-out name the inks."""
    from ajslice.gui import inkplan as IP
    from ajslice.gui import viewdata as VD
    from ajslice.gui.workspace import Workspace
    pd = IP.build_view(two_inks)
    ws = Workspace(gl=False, persist=False)
    ws.resize(1200, 800)
    try:
        ws.show_plan_data(pd)
        assert ws.pd is pd and ws.layer() == 0
        seen = [ws.layer()]
        ws.nav.set_playing(True)
        for _ in range(pd.n + 2):
            ws.nav._tick()
            seen.append(ws.layer())
        assert not ws.nav.playing
        steps = list(dict.fromkeys(seen))
        assert steps == list(range(pd.n))                       # every layer, in the order the files print
        runs = [pd.ink.run_index(k) for k in steps]
        assert runs == sorted(runs) and runs[0] == 0 and runs[-1] == 1
        ws.set_layer(3)
        assert "ink A" in ws.nav.readout.text()
        ws.set_layer(30)
        assert "ink B" in ws.nav.readout.text() and pd.ink.order_line() in ws.nav.readout.toolTip()
        cells = ws.nav.strip.ink_cells(400)
        c = VD.view_colors(ws.nav.strip.theme)
        assert [col for _x0, _x1, col in cells] == pd.ink.palette(c) and cells[0][1] <= cells[1][0] + 1
        # Watch it print plays the layers of the print in the same order (its sequence is the shown plan's)
        ws.set_layer(19)
        ws.set_mode("layer")
        ws.set_print_mode(True)
        assert ws.print_state()["k"] == 19
        ws.print_step_layer()
        assert ws.layer() == 20 and pd.ink.run_index(ws.layer()) == 1
        ws.set_print_mode(False)
    finally:
        ws.shutdown()
        ws.close()


# --------------------------------------------------------------------------------------------- single-ink plans
def test_a_single_ink_plan_draws_as_before(qapp):
    """No ink on the plan: the views use their own colours and legends; colouring a split on and off again gives back
    exactly what was drawn."""
    from ajslice.gui import inkplan as IP
    from ajslice.gui import viewdata as VD
    from ajslice.gui.workspace import Workspace
    from ajslice.pipeline import slice_stl
    from ajslice.model import ProcessProfile
    prof = ProcessProfile.from_nozzle(300, critical_angle_deg=40.0, arc_diameter_um=30.0, layer_height_um=2.0)
    res = slice_stl(str(TOWER), prof)
    plan = res.plan
    ws = Workspace(gl=False, persist=False)
    ws.resize(1200, 800)
    try:
        ws.show_plan(plan, ())
        ws.set_mode("layer")
        ws.set_layer(120)
        lv, nav = ws.layer_view, ws.nav
        assert getattr(ws.pd, "ink", None) is None and lv.ink_colors(120) is lv.colors
        before = (_pens(lv), [e[:3] for e in lv._legend_entries(ws.pd.layer(120))], lv.caption.plain_lines(),
                  nav.readout.text(), nav.strip.ink_cells(300))
        assert before[0] == {lv.colors["ok"].upper()} and before[4] == []
        assert not any(t.startswith("ink ") for _k, _c, t in before[1])
        assert type(ws.pd.buildup()) is VD.BuildupBuffers
        ws.set_inks(IP.split_preview(plan, [(0, "300"), (100, "300-LFP")]))          # a split: colours on …
        assert _pens(lv) != before[0] and nav.strip.ink_cells(300)
        ws.set_inks(None)                                                            # … and off again
        after = (_pens(lv), [e[:3] for e in lv._legend_entries(ws.pd.layer(120))], lv.caption.plain_lines(),
                 nav.readout.text(), nav.strip.ink_cells(300))
        assert after == before and type(ws.pd.buildup()) is VD.BuildupBuffers
        assert not nav.split_btn.isVisible()                    # Split here only where a window offers it
    finally:
        ws.shutdown()
        ws.close()


# --------------------------------------------------------------------------------------------- C3 in the window
@pytest.mark.slow
def test_split_here_on_a_tower_in_the_window(qapp, tmp_path, monkeypatch):
    """The real window: slice a tower, Split here at layer 100 → two Z bands coloured with their legend at once, the
    same bands in the tool's typed segments; the regenerated result shows each run in its ink; Show the single-ink plan
    keeps the bands' colours; undo / redo; the project keeps the bands."""
    from PySide6.QtCore import QPoint

    from ajslice.gui import inkplan as IP
    from .test_gui_app import _build_win, _close_win, load, pump, slice_and_wait, wait
    w = _build_win(tmp_path, monkeypatch)
    try:
        load(w, TOWER)
        slice_and_wait(w)
        main = w._ink_main()
        other = "300-LFP" if main != "300-LFP" else "300"
        n = w.ps.plan.n_layers
        nav = w.ws.nav
        assert getattr(w.ws.pd, "ink", None) is None and nav.split_btn.isVisible() and nav.split_btn.isEnabled()
        w.ws.set_mode("layer")
        w.ws.set_layer(100)
        menu = nav.split_menu
        nav._slider_menu(QPoint(5, 5))                       # right-click on the slider: the same menu
        pump(0.05)
        menu.hide()
        texts = [a.text() for a in menu.actions()]
        assert texts[0] == f"Split at layer 100 (of 0–{n - 1})" and f"Layers 100–{n - 1} print with" in texts
        above = next(a for a in menu.actions() if a.text().startswith("Layers 100"))
        pick = next(a for a in above.menu().actions() if a.text() == f"ink {other}")
        pick.trigger()
        # at once: the bands on the single-ink plan, coloured, with a legend; the typed tool shows the same bands
        assert w.bands() == [(0, main), (100, other)]
        ink = w.ws.pd.ink
        assert ink is not None and ink.mode == "split" and w.ws.pd.plan is w.ps.plan
        legend = [e[2] for e in w.ws.layer_view._legend_entries(w.ws.pd.layer(100))]
        assert legend[:2] == [f"ink A ({main})", f"ink B ({other}) — this layer"]
        assert len(nav.strip.ink_cells(300)) == 2
        # 2026-12-13 (1.9): the split is kept in the material map (heights above the plate, one store for Z bands):
        # the typed segments are the map's, the split's layer × the plan's layer height (was a count of layers)
        h = float(w.ps.plan.profile.layer_height_um)
        assert [(b.ink, b.top_um) for b in w.material_map.z_bands] == [(main, 100 * h), (other, None)]
        assert w._multi_sheet.segments_edit.text() == w.material_map.segments_text() == f"{main}:{100 * h:g}um,{other}:top"
        assert w._multi_sheet.current_mode() == "height"
        assert w.ink_banner.isVisible() and "Regenerating" in w.ink_banner._text.text()
        # regenerated in the background: the result per ink on screen
        assert wait(lambda: w._ink_pd is not None and w._ink_state == "", 120), (w._ink_state, w._ink_why)
        pd = w.ws.pd
        assert pd is w._ink_pd and w._ink_shown and pd.ink.mode == "height"
        assert [(r.ink, r.k0, r.n) for r in pd.ink.runs] == [(main, 0, 100), (other, 100, n - 100)]
        # 1.9: the banner is one caption line (the app's caption rule); the order in words is its tooltip
        assert pd.ink.order_line() in w.ink_banner._text.toolTip() and "ink A" in w.ink_banner._text.text()
        w.ws.set_layer(150)
        pump(0.05)
        assert _pens(w.ws.layer_view) == {pd.ink.palette(w.ws.layer_view.colors)[1].upper()}
        assert "ink B, run 2 layer 50" in w.inspector.layer.sub.text()
        # back to the single-ink plan: the split stays coloured on it
        w.show_single_plan()
        assert w.ws.pd.plan is w.ps.plan and w.ws.pd.ink is not None and w.ws.pd.ink.mode == "split"
        # undo removes the split (its colours go), redo brings it back
        w.do_undo()
        pump(0.05)
        assert w.bands() == [] and getattr(w.ws.pd, "ink", None) is None
        w.do_redo()
        pump(0.05)
        assert w.bands() == [(0, main), (100, other)] and w.ws.pd.ink is not None
        assert wait(lambda: w._ink_state == "", 120)
        data, _members = w.g3_capture()
        # 2026-12-13 (1.9): the project keeps the bands once, in the material map (no separate "inks" entry)
        assert "inks" not in data
        assert [(b["ink"], b["top_um"]) for b in data["materials"]["z_bands"]] == [(main, 100 * h), (other, None)]
        w.clear_splits()
        assert w.bands() == [] and "inks" not in w.g3_capture()[0] and not w.material_map.z_bands
    finally:
        sheet = w._multi_sheet
        if sheet is not None and sheet.running():
            sheet.cancel_slice()
        w.dialogs.ask = lambda *a, **k: "discard"
        _close_win(w)


def test_bands_cut_merge_and_read_as_segments():
    from ajslice.gui import inkplan as IP
    b = IP.split([(0, "300")], 200, 120, "300-LFP")
    assert b == [(0, "300"), (120, "300-LFP")] and IP.segments_text(b, 200) == "300:120,300-LFP:top"
    b = IP.split(b, 200, 40, "300-NMC", "below")
    assert b == [(0, "300-NMC"), (40, "300"), (120, "300-LFP")]
    assert IP.split(b, 200, 40, "300-NMC", "above") == [(0, "300-NMC"), (120, "300-LFP")]      # neighbours merge
    assert IP.unsplit(b, 200, 120) == [(0, "300-NMC"), (40, "300")]
    assert IP.normalize([(250, "300"), (0, "300-LFP")], 200) == [(0, "300-LFP")]                 # above the top: gone
    assert not IP.is_split([(0, "300")], "300") and IP.is_split([(0, "300-LFP")], "300")
    sp = IP.split_preview(None, [(0, "300"), (120, "300-LFP")], 200)
    assert sp.order_line() == "Ink A (300) prints first, 120 layers; then ink B (300-LFP), 80 layers."


# --------------------------------------------------------------------------------------------- the manta
@pytest.mark.slow
def test_manta_two_inks_both_runs_in_their_colours():
    """The maintainer's manta (third-party; only where AJSLICE_TEST_MODELS names its folder), 200 µm tall, by height
    in two inks: both runs are shown, each in its colour, in print order."""
    folder = os.environ.get("AJSLICE_TEST_MODELS", "")
    stl = Path(folder) / "manta.stl" if folder else None
    if stl is None or not stl.is_file():
        pytest.skip("AJSLICE_TEST_MODELS does not name the folder of manta.stl")
    from ajslice.gui import inkplan as IP
    from ajslice.gui import viewdata as VD
    o = MM_SVC.slice_by_height(stl, "300:40,300-LFP:top", target_height_mm=0.2, workers=1, values=VALUES,
                               name="manta_inks")
    pd = IP.build_view(o)
    ink = pd.ink
    assert [(r.ink, r.k0, r.n) for r in ink.runs] == [("300", 0, 40), ("300-LFP", 40, pd.n - 40)]
    c = VD.view_colors("dark")
    a, b = ink.palette(c)
    drawn = {ink.color_at(k, c) for k in range(pd.n) if pd.layer(k).has_deposits}
    assert drawn == {a, b}
    assert ink.order_line().startswith("Ink A (300) prints first, 40 layers; then ink B (300-LFP)")
