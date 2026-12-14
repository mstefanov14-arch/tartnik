"""1.9 (join of the multi-material pieces): one store for the Z bands, the sheet writing back, an embedded model
whose file is gone, the copied command's size, and a size scaled apart in Z.

(Items 6 and 7, after the build-up solid joined:) the build-up solid takes the inks' colours from the per-ink plan on
screen and none for a plan without inks; the 2-D bead-width overlay draws a pillar Arc as the disc it prints
(`model.printed_arc_radius_for`), as the playback, the checks and the solid do.

1. One store for Z bands — *Split here* on the layer slider writes the material map's Z bands (heights above the plate);
   the slider, the views (in the map's colours) and the Materials panel read them from the map; a band edit is one
   step of the map's undo kind; the project keeps the bands once; a project saved with the older split bands opens
   with them in the map.  On a plan's layer grid the map's bands take the layers the command line gives them.
2. The sheet writes back — an assignment changed in the multi-material sheet (segments, body inks, default ink,
   method) updates the map in one undo step, so the views, the panel and the next sheet agree.
3. An embedded model whose file is gone slices (from its own bytes): the same plan as the file itself.
4. Copy CLI's --height / --scale read back to exactly the size the sheet slices.
5. A window size that scales the height separately (Fit in a box) is refused in one plain line, not sliced uniformly.

Geometry: the synthetic fixtures SYNTH_mm_bar_posts (a bar across two posts: three bodies) and
SYNTH_cyl_vertical_d60_h400 (a tower); inks of presets 300 and 300-LFP.  The three values below are test inputs, not
process values."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import os
import shlex
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from ajslice.material_map import MaterialMap, ZBand

REPO = Path(__file__).resolve().parents[2]
BARS = REPO / "fixtures" / "synthetic_mm" / "SYNTH_mm_bar_posts.stl"
TOWER = REPO / "fixtures" / "synthetic" / "SYNTH_cyl_vertical_d60_h400.stl"
VALUES = {"critical_angle_deg": 40.0, "arc_diameter_um": 30.0, "layer_height_um": 2.0}      # test inputs


# --------------------------------------------------------------------------------------------- Qt-free
@pytest.mark.tier0
@pytest.mark.parametrize("h", [pytest.param(2.0, id="h2"), pytest.param(2.5, id="h2p5"), pytest.param(1.7, id="h1p7")])
def test_map_bands_on_a_layer_grid_are_the_command_lines_layers(h):
    """`bands_from_map` gives each band the layers `multimat.plan_segments` gives it for the map's segments text, and a
    split made on the grid (`map_bands`) comes back to the same layers."""
    from ajslice import multimat as MM
    from ajslice.gui import inkplan as IP
    vals = dict(VALUES, layer_height_um=h)
    n = 200
    for tops in ([60.0, None], [45.0, 101.3, None], [3.0, 5.0, None], [h * 37, h * 120, None]):
        mm = MaterialMap()
        inks = ["300", "300-LFP", "300"][: len(tops)]
        mm.set_z_bands(list(zip(inks, tops)))
        specs = MM.parse_segments(mm.segments_text())
        segs, _notes = MM.plan_segments(specs, n * h, values=vals)
        want = IP.normalize([(s.k_start, s.spec.profile_ref) for s in segs], n)
        assert IP.bands_from_map(mm.z_bands, n, h) == want, (tops, h)
    for bands in ([(0, "300"), (100, "300-LFP")], [(0, "300-LFP"), (37, "300"), (150, "300-LFP")]):
        zb = [ZBand(ink, top) for ink, top in IP.map_bands(bands, n, h)]
        assert IP.bands_from_map(zb, n, h) == bands


@pytest.mark.tier0
def test_copy_cli_size_reads_back_exactly():
    """--height (µm) and --scale as the command line parses them give exactly the sheet's target (it was 6 significant
    digits: 1234.567 µm became 1234.57)."""
    from ajslice import cli
    from ajslice.services import multimat as MM_SVC
    parser = cli.build_parser()
    for h_um in (1234.567, 333.333, 99999.999, 0.001, 100.0, 512.125, 70.003):
        tgt = h_um / 1000.0                                      # the sheet's own target (`_transform_args`)
        cmd = MM_SVC.build_multi_cli_command("height", "m.stl", target_height_mm=tgt, segments="300:top")
        a = parser.parse_args(shlex.split(cmd)[1:])
        assert a.height / 1000.0 == tgt, cmd                    # the command line's `target = a.height / 1000.0`
    for sc in (1.23456789, 0.33333, 0.0001, 2.5):
        cmd = MM_SVC.build_multi_cli_command("body", "m.stl", scale=sc, bodies="1:300")
        a = parser.parse_args(shlex.split(cmd)[1:])
        assert a.scale == sc, cmd
    assert "--height 1234.567" in MM_SVC.build_multi_cli_command("height", "m.stl", target_height_mm=1.234567,
                                                                 segments="300:top")


PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300LFP")]


def _prof(preset: str):
    from ajslice.model import ProcessProfile
    if preset == "300":
        return ProcessProfile.from_nozzle(300, critical_angle_deg=40.0, arc_diameter_um=30.0, layer_height_um=2.0)
    return ProcessProfile.from_nozzle("300-LFP")


@pytest.mark.parametrize("preset", PRESETS)
def test_the_2d_bead_overlay_draws_the_disc_a_drop_prints(preset):
    """Item 7: Layer 2D's bead-width discs are the drops' printed discs — the radius of the playback's drop strokes
    (`coverage.deposition_sequence`, `model.printed_arc_radius_for`), not ArcR; the toolpath ring stays at ArcR."""
    from ajslice.gui import viewdata as VD
    from ajslice.model import printed_arc_radius_for
    from ajslice.pipeline import slice_stl
    from ajslice.preview.coverage import deposition_sequence
    plan = slice_stl(str(BARS), _prof(preset)).plan
    pd = VD.PlanData(plan, [])
    seen = 0
    for k in range(plan.n_layers):
        g = pd.layer(k)
        drops = {(round(st.points[0, 0] * 1000.0, 3), round(st.points[0, 1] * 1000.0, 3)): st.width_mm * 500.0
                 for st in deposition_sequence(plan, k, include_travel=False) if st.kind == "drop"}
        for (x, y, r, _st) in g.discs:
            assert r == pytest.approx(drops[(round(x, 3), round(y, 3))], abs=1e-9)
            seen += 1
        for c in plan.columns:
            for (kk, _x, _y) in c.centers:
                if kk == k:
                    arc_r = c.radius_at(k) * 1000.0
                    assert any(r == pytest.approx(printed_arc_radius_for(plan.profile, c.radius_at(k)) * 1000.0)
                               and abs(r - arc_r) > 1.0 for (_x2, _y2, r, _s) in g.discs)
    assert seen > 0


# --------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from ajslice.ui import jobs as J

    from .test_gui_app import _build_win, _close_win
    J.RESULTS.clear()
    w = _build_win(tmp_path, monkeypatch)
    w.settings.set_values(VALUES)
    w.settings.confirm.setChecked(True)
    yield w
    sheet = w._multi_sheet
    if sheet is not None and sheet.running():
        sheet.cancel_slice()
    w.dialogs.ask = lambda *a, **k: "discard"
    _close_win(w)


def _open(w, path) -> None:
    from .test_gui_app import settle, wait
    w.open_model(str(path))
    assert wait(lambda: w.model is not None, 30)
    settle(w)
    assert wait(w.material_bodies_ready, 60)


def _pens(view, z: float = 10.0) -> set:
    return {it.pen().color().name().upper() for it in view.group.childItems() if it.zValue() == z}


def test_split_here_writes_the_map_the_views_and_panel_read_it(win, tmp_path):
    """Item 1: the slider's split is the map's Z bands; the slider, the Layer 2D colours and the panel show the same
    bands; a band typed in the panel moves the slider's; undo is the map's; the project keeps the bands once."""
    from .test_gui_app import pump, settle, slice_and_wait, wait
    w = win
    _open(w, TOWER)
    slice_and_wait(w)
    main = w._ink_main()
    other = "300-LFP" if main != "300-LFP" else "300"
    n, h = w.ps.plan.n_layers, float(w.ps.plan.profile.layer_height_um)
    steps = len(w.undo.stack.done)
    w.split_here(100, other)
    mm = w.material_map
    assert [(b.ink, b.top_um) for b in mm.z_bands] == [(main, 100 * h), (other, None)] and mm.method == "height"
    assert w.bands() == [(0, main), (100, other)]
    assert len(w.undo.stack.done) - steps == 1 and w.undo.stack.done[-1].kind == "material"
    # the views read the map's colours; the panel names the same layers as the slider
    ink = w.ws.pd.ink
    assert ink is not None and ink.mode == "split" and list(ink.bands) == [(0, main), (100, other)]
    assert ink.fixed == [mm.colour_of_ink(main), mm.colour_of_ink(other)]
    w.ws.set_mode("layer")
    w.ws.set_layer(150)
    pump(0.05)
    assert _pens(w.ws.layer_view) == {mm.colour_of_ink(other).upper()}
    line = w.material_panel.bands_line.text()
    assert "layers 0–99" in line and f"layers 100–{n - 1:,}" in line, line
    assert wait(lambda: w._ink_state == "", 120), (w._ink_state, w._ink_why)
    # a band split in the panel (µm) is on the slider at once (its layer on this grid)
    w.material_panel.split_field.setValue(150 * h)
    w.material_panel.split_ink.setCurrentIndex(w.material_panel.split_ink.findData(main))
    w.material_panel._split()
    assert w.bands() == [(0, main), (100, other), (150, main)]
    assert w.ws.pd.ink is not None and list(w.ws.pd.ink.bands) == w.bands()
    assert "layers 150–" in w.material_panel.bands_line.text()
    # undo / redo of the map's step move the slider's bands too
    w.do_undo()
    pump(0.05)
    assert w.bands() == [(0, main), (100, other)]
    w.do_undo()
    pump(0.05)
    assert w.bands() == [] and getattr(w.ws.pd, "ink", None) is None and not mm.z_bands
    w.do_redo()
    pump(0.05)
    assert w.bands() == [(0, main), (100, other)]
    assert wait(lambda: w._ink_state == "", 120)
    settle(w)
    data, _m = w.g3_capture()
    assert "inks" not in data and [(b["ink"], b["top_um"]) for b in data["materials"]["z_bands"]] == \
        [(main, 100 * h), (other, None)]


def test_a_project_with_the_older_split_bands_opens_into_the_map(win, tmp_path):
    """Item 1: a project saved with the split as layers of the plan ("inks") opens with those bands in the map."""
    from .test_gui_app import settle, wait
    w = win
    _open(w, TOWER)
    assert w.save_project_as()
    proj = Path(w.project_path)
    old = tmp_path / "older.ajslice"
    with zipfile.ZipFile(proj) as zin, zipfile.ZipFile(old, "w") as zout:
        for it in zin.infolist():
            raw = zin.read(it.filename)
            if it.filename == "project.json":
                data = json.loads(raw)
                data.pop("materials", None)
                data["inks"] = {"bands": [[0, "300"], [120, "300-LFP"]], "layers": 200}
                raw = json.dumps(data).encode("utf-8")
            zout.writestr(it, raw)
    w.dialogs.ask = lambda *a, **k: "discard"
    w.open_project(old)
    assert wait(lambda: w.model is not None and not w._g3_loading, 60)
    settle(w)
    h = float(w.settings.state().prof.layer_height_um)
    mm = w.material_map
    assert [(b.ink, b.top_um) for b in mm.z_bands] == [("300", 120 * h), ("300-LFP", None)] and mm.method == "height"
    data, _m = w.g3_capture()
    assert "inks" not in data and len(data["materials"]["z_bands"]) == 2


def test_the_sheet_writes_back_into_the_map(win, tmp_path, monkeypatch):
    """Item 2: segments typed in the sheet, then body inks and a default ink, go into the map (one undo step each, once
    the edits pause); the panel shows them; the next sheet reads them; the inks' views take the map's colours."""
    from .test_gui_app import pump, settle, wait
    monkeypatch.chdir(tmp_path)
    w = win
    _open(w, BARS)
    sheet = w.open_multi()
    assert sheet.wait_idle(60.0) and wait(sheet.reading_window_model, 30)
    if sheet.current_mode() != "height":
        sheet.mode_ctrl.set_current("height", emit=True)
    steps = len(w.undo.stack.done)
    sheet.segments_edit.setText("300:20,300-LFP:top")          # typed: textChanged, as a key press gives it
    mm = w.material_map
    assert wait(lambda: bool(mm.z_bands), 5)                    # written back once the edits pause
    assert [(b.ink, b.top_um) for b in mm.z_bands] == [("300", 20 * VALUES["layer_height_um"]), ("300-LFP", None)]
    assert mm.method == "height" and len(w.undo.stack.done) - steps == 1
    assert w.undo.stack.done[-1].kind == "material" and w.undo.stack.undo_text().startswith("Multi-material")
    assert sheet.segments_edit.text() == "300:20,300-LFP:top"   # the sheet keeps what was typed
    assert "300-LFP" in w.material_panel.bands_line.text()
    w.do_undo()
    assert not mm.z_bands
    w.do_redo()
    assert len(mm.z_bands) == 2
    # by body: body inks and the default ink, through the sheet's own controls
    sheet.mode_ctrl.set_current("body", emit=True)
    assert sheet.wait_idle(60.0) and sheet._bodies_info is not None
    for b, ink in ((1, "300"), (2, "300"), (3, "300-LFP")):
        sheet.set_body_profile(b, ink)
    sheet.default_profile_combo.setCurrentIndex(sheet.default_profile_combo.findText("300"))
    steps = len(w.undo.stack.done)
    assert sheet.write_back()
    assert mm.body_inks() == {1: "300", 2: "300", 3: "300-LFP"} and mm.default_ink == "300" and mm.method == "body"
    assert len(w.undo.stack.done) - steps == 1 and not sheet.write_back()      # nothing new: no second step
    assert [g.ink for g in mm.groups] == ["300", "300-LFP"]
    # the next sheet reads the map (a sheet made afresh)
    sheet.close_sheet()
    sheet.deleteLater()
    w._multi_sheet = None
    pump(0.05)
    nxt = w.open_multi()
    assert nxt.wait_idle(60.0) and wait(lambda: nxt._bodies_info is not None, 30)
    assert nxt.current_mode() == "body" and nxt._collect_body_inputs()[:2] == ("1:300,2:300,3:300-LFP", "300")
    # sliced: the inks' views take the map's colours
    nxt.name_edit.setText("JOIN")
    nxt.start_slice()
    assert nxt.wait_idle(120.0) and nxt._outcome is not None, nxt.run_banner._text.text()
    assert wait(lambda: w._ink_pd is not None and w._ink_state == "", 60)
    settle(w)
    pd = w._ink_pd
    assert pd.ink.fixed == [mm.colour_of_ink(i) for _s, i in pd.ink.inks()]
    nxt.close_sheet()


def test_an_embedded_model_whose_file_is_gone_slices(win, tmp_path, monkeypatch):
    """Item 3: Slice (and so Optimize and Export) of a project's embedded copy whose file is gone: its bytes are
    sliced — the same .lsp as the file itself — and the temporary file is removed."""
    import tempfile

    from ajslice.gui.export import lsp_for_stem
    from ajslice.gui.project import load_model_bytes

    from .test_gui_app import settle, slice_and_wait
    w = win
    _open(w, BARS)
    slice_and_wait(w)
    want = lsp_for_stem(w.ps.plan, {}, "SYNTH_join")
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    w._model_loaded(load_model_bytes(BARS.read_bytes(), BARS.name, str(tmp_path / "gone" / BARS.name)))
    settle(w)
    assert not Path(w.model.path).exists()
    slice_and_wait(w)
    assert w._job_msg is None and w.ps.plan.source_stl == BARS.name
    assert lsp_for_stem(w.ps.plan, {}, "SYNTH_join") == want
    assert not [p for p in scratch.iterdir() if p.name.startswith("ajslice_mm_model_")]
    ok, why = w._optimize_gate()
    assert ok or not why.startswith("Slice an STL first")      # Optimize is no longer blocked by a failed slice


def test_a_size_scaled_apart_in_z_is_refused(win, tmp_path, monkeypatch):
    """Item 5: Fit in a box with the height scaled separately — the sheet says so in one line, does not slice, and
    Copy CLI is off; a height typed in the sheet slices as asked."""
    from .test_gui_app import pump, settle, wait
    monkeypatch.chdir(tmp_path)
    w = win
    _open(w, BARS)
    card = w.model_card
    card.mode.set_current("fit", emit=True)
    card.fit_w.setValue(100.0)
    card.fit_h.setValue(60.0)
    card.fit_sep.setChecked(True)
    card._typed("fit")
    pump(0.05)
    sc = card.size_choice(w.settings.state().prof)
    assert sc.z_scale is not None and sc.z_scale != sc.scale
    settle(w)
    sheet = w.open_multi()
    assert sheet.wait_idle(60.0) and wait(sheet.reading_window_model, 30)
    line = sheet.ZSEP_LINE
    assert sheet.zsep_refusal() == line and sheet.refusal_text() == line and "\n" not in line
    assert sheet.height_field.value() is None and sheet.scale_field.value() is None   # no uniform size taken
    assert not sheet.copy_cli_btn.isEnabled()
    sheet.start_slice()
    assert not sheet.running() and sheet._outcome is None and sheet.refusal_text() == line
    assert w.multi_sheet().request_run() == line
    sheet.height_field.setValue(60.0)                          # the user's own height
    sheet.height_field.valueEdited.emit(60.0)
    assert sheet.zsep_refusal() is None and sheet.copy_cli_btn.isEnabled() and sheet.run_banner.isHidden()
    a = __import__("ajslice.cli", fromlist=["build_parser"]).build_parser().parse_args(
        shlex.split(sheet.cli_edit.text())[1:])
    assert a.height == 60.0
    sheet.close_sheet()


def test_the_build_up_solid_takes_the_inks_colours(win):
    """Item 6: the build-up solid's colour hook follows the inks on screen — a Z split on the single-ink plan, the
    result per ink — in the colours the other views draw (the map's), and is cleared when the plan has no inks.  No
    OpenGL here: the view is made without being shown and its mesh (built off the GUI thread) is read."""
    from ajslice.gui import view3d as V3

    from .test_gui_app import pump, settle, slice_and_wait, wait
    w = win
    _open(w, TOWER)
    slice_and_wait(w)
    bv = V3.make_buildup_view()
    bv.resize(900, 700)
    old = w.ws.build_view
    w.ws.build_view = bv                                   # the real build-up view in place of the GL fallback
    try:
        w._ink_feed_solid()
        assert bv._ink is None                             # the single-ink plan: today's colours
        main = w._ink_main()
        other = "300-LFP" if main != "300-LFP" else "300"
        w.split_here(100, other)
        mm = w.material_map
        ca, cb = mm.colour_of_ink(main), mm.colour_of_ink(other)
        assert bv._ink is not None and bv._ink(50, None) == ca and bv._ink(150, None) == cb
        bv.set_plan(w.ws.pd)
        assert wait(lambda: bv.sm is not None, 120)
        sm = bv.sm
        assert set(sm.ink) == {ca, cb}
        for i in range(sm.n_prisms):                       # each prism in its band's ink, none across the split
            assert sm.ink[i] == (ca if sm.k1[i] <= 100 else cb) and (sm.k1[i] <= 100 or sm.k0[i] >= 100)
        # the result per ink on screen: its own hook, the same colours by run
        assert wait(lambda: w._ink_pd is not None and w._ink_state == "", 120), (w._ink_state, w._ink_why)
        settle(w)
        assert w.ws.pd is w._ink_pd and bv._ink is not None
        runs = w._ink_pd.ink.runs
        assert bv._ink(runs[0].k0, None) == ca and bv._ink(runs[1].k0 + 1, None) == cb
        # no inks on screen: cleared
        w.clear_splits()
        pump(0.05)
        assert getattr(w.ws.pd, "ink", None) is None and bv._ink is None
    finally:
        w.ws.build_view = old
        bv.shutdown_solid()
        bv.deleteLater()
