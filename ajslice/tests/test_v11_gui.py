"""
v1.1 Phase 1: the v1.0.0 test notes in the app (docs/PLAN_v1.1.md A1, A2, A4, A5, A7 + the 0-FAIL gate).

* A1 — *Use this design* holds the design in memory (no folder, nothing written), marks it "Optimized design — not
  saved", Export writes the .lsp / summary / plan.json AND its STL; close / open / New ask Export · Discard · Cancel; an
  edit offers "Re-run the optimizer" or "Slice the optimized shape as is" (in memory, never the staircase STL);
* A2 — ONE active profile: the sheet, the optimizer call, the envelope diagnosis and the slice's diagnosis all get the
  header's values; Change… and the joint page write to the header;
* A4 — Watch it print: layer after layer on one clock, the 3D layer = the 2D layer at every paint on a 200+ layer plan,
  frames dropped (never fallen behind), skip repeated layers, step one layer, Esc, Save as video (frame count);
* A5 — Layers / Height on the pad and wavy cards, mirrored with Settings › Passes; the rotation row only with J's
  generator;
* A7 — "Jointed (N of M links move)" / "Solid body (links fused)", one colour per body, per-link lines, the section with
  the open gap, the STL with each body its own shell (the per_body, feature-detected).

The optimizer is the contract stub (`_v10_stub_optimizer`) or a synthetic candidate built here — no third-party model.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from ajslice.gui import design as D  # noqa: E402
from ajslice.gui import playback as PB  # noqa: E402
from ajslice.optimize.contracts import Candidate, Metrics, OpReport, SectionStack  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

from .test_gui_app import load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401
from .test_v10_gui_optimizer import MUSHROOM, run_sheet, sliced_mushroom, stub  # noqa: E402,F401


# --------------------------------------------------------------------------- #
# synthetic designs (SYNTHETIC — built here, never a print)
# --------------------------------------------------------------------------- #
def link_pair_candidate(prof, *, gap_mm: float = 0.1, n: int = 20, fused: bool = False) -> Candidate:
    """Two boxes `gap_mm` apart (a jointed link pair) — or, fused, one body — sliced with `slice_sections`."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    from ajslice.optimize.stack import stack_to_mesh
    from ajslice.pipeline import slice_sections
    h = float(prof.layer_height_mm)
    a = box(-0.6, -0.2, -gap_mm / 2, 0.2)
    b = box(gap_mm / 2, -0.2, 0.6, 0.2)
    sec = unary_union([a, b]) if not fused else box(-0.6, -0.2, 0.6, 0.2)
    st = SectionStack(sections=[sec] * n, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h,
                      name="LinkPair", meta={"intent": "preserve"})
    if fused:
        ops = [OpReport(op="lowpoly_rigid", summary="Links fused into one body", elements_before={"bodies": 2},
                        elements_after={"bodies": 1})]
        el = {"bodies": (2, 1)}
        name = "Low-poly body"
    else:
        ops = [OpReport(op="articulate_chevron", params={"gap_um": gap_mm * 1000.0},
                        summary="1 link → chevron joint: 100 µm open all round",
                        details=["gap: 100 µm (synthetic)",
                                 "link 1: chevron joint (body 1 arches over body 2, interlock) — captures the tongue",
                                 "closest the bodies come on any layer: 100 µm"],
                        elements_before={"bodies": 2}, elements_after={"bodies": 2, "joints": 1, "fused_links": 0})]
        el = {"bodies": (2, 2)}
        name = "Chevron joints"
    res = slice_sections(st, prof, name=f"LinkPair_{'solid' if fused else 'joint'}")
    c = H.status_counts(H.layer_status_for(res)["statuses"])
    m = Metrics(volume_iou=1.0, silhouette_iou={"top": 1.0, "side": 1.0}, mean_dist_um=0.0, max_dist_um=0.0,
                volume_ratio=1.0, added_mm3=0.0, removed_mm3=0.0, elements=el, fail_layers=int(c.get("fail", 0)),
                warn_layers=int(c.get("warn", 0)))
    return Candidate(name=name, intent="preserve", ops=ops, stack=st, metrics=m, result=res, mesh=stack_to_mesh(st))


def use_first(win):
    sh = run_sheet(win)
    cand = sh.candidates[0]
    sh.panes[1].use.click()
    pump(0.3)
    settle(win)
    return sh, cand


# --------------------------------------------------------------------------- #
# A1 — preview without saving
# --------------------------------------------------------------------------- #
def test_a1_use_holds_the_design_in_memory_and_export_writes_its_stl(win, stub, tmp_path):
    sliced_mushroom(win)
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".ini")
    sh, cand = use_first(win)
    ps = win.ps
    assert ps.optimized["unsaved"] and ps.result is cand.result and ps.mesh is cand.mesh
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".ini") == before
    assert not Path(win.model.path).exists()                              # the model is the design, in memory
    assert "Optimized design — not saved" in win.windowTitle()
    assert "Optimized design — not saved" in win.statusbar_w.model.text()
    assert "Optimized design — not saved" in win.model_card.file_line.text()
    assert win.opt_banner.isVisible() and win.b_opt_export.isVisible() and not win.b_opt_rerun.isVisible()
    # the size card holds the design at its own size (×1), not the suggestion
    st = win.settings.state()
    size = win.model_card.size_choice(st.prof)
    assert size.height_mm == pytest.approx(D.design_height_mm(cand), rel=1e-3)
    # Export: the usual files + the design's STL (each body its own shell when C's per_body exists)
    win.open_export()
    xs = win._export_sheet
    assert xs.r_stl is not None
    assert wait(lambda: xs.bundle is not None and xs.stl is not None, 120)
    assert xs.stl[:5] != b"solid" or len(xs.stl) > 84
    xs.b_all.click()
    pump(0.2)
    names = sorted(p.name for p in win.dialogs.folder_path.iterdir())
    stem = cand.result.plan.name
    assert {f"{stem}.stl", f"{stem}.lsp"} <= set(names), names
    assert not win.ps.optimized["unsaved"] and "not saved" not in win.windowTitle()


@pytest.mark.parametrize("answer", ["cancel", "export", "discard"])
def test_a1_close_open_new_ask_export_discard_cancel(win, stub, answer):
    sliced_mushroom(win)
    use_first(win)
    asked = []

    def ask(title, text, choices):
        asked.append((title, text, [k for k, _ in choices]))
        return answer
    win.dialogs.ask = ask
    design_plan = win.ps.plan
    win.reset()                                                   # New / Reset
    assert asked and asked[-1][2] == ["export", "discard", "cancel"] and "not saved" in asked[-1][1]
    if answer == "discard":
        assert win.ps is None and win.model is None
        return
    assert win.ps is not None and win.ps.plan is design_plan    # nothing lost
    if answer == "export":
        assert win._export_sheet is not None and win._export_sheet.isVisible()
        win._export_sheet.close_sheet()
    win.open_model(str(MUSHROOM))                                 # opening another model asks too
    assert len(asked) == 2 and win.ps.plan is design_plan
    from PySide6.QtGui import QCloseEvent
    ev = QCloseEvent()
    win.closeEvent(ev)                                           # closing asks: Cancel / Export keep the window open
    assert len(asked) == 3 and not ev.isAccepted()
    win.dialogs.ask = lambda *a: "discard"                       # the fixture closes the window


def test_a1_an_edit_offers_rerun_or_slice_as_is_in_memory(win, stub):
    sliced_mushroom(win)
    _sh, cand = use_first(win)
    # a SETTING edit: the design's own sections are re-checked with it (no file, no staircase STL)
    win.settings.rows()["clearance_um"].field.setValue(70.0)
    win.settings._edited("clearance_um")
    settle(win)
    g = win.slice_gate()
    # v1.2 (2026-11-05): the button reads "Slice as is" (buttons ≤ 3 words); same action
    assert g["action"] == "opt_slice" and g["text"] == "Slice as is"
    assert win.b_opt_rerun.isVisible() and win.b_opt_asis.isVisible()
    how = D.slice_plan(cand, win.settings.state().prof, win.model_card.size_choice(win.settings.state().prof).height_mm)
    assert how["how"] == "recut" or how["how"] == "sections"
    seen = []
    import ajslice.pipeline as PL
    real = PL.slice_stl
    PL.slice_stl = lambda *a, **k: seen.append(a) or real(*a, **k)
    try:
        win.b_opt_asis.click()
        assert wait(lambda: win.job is None, 120)
        settle(win)
    finally:
        PL.slice_stl = real
    assert not seen                                               # never the file pipeline
    ps = win.ps
    assert ps.optimized and ps.optimized["unsaved"] and not ps.optimized.get("dirty")
    assert ps.optimized.get("candidate") is cand and ps.plan.profile.clearance_um == pytest.approx(70.0)
    assert any("sliced as is" in str(n) for n in ps.notes)
    # a SIZE edit → Re-run the optimizer: the ORIGINAL model, the header's profile, the new height
    win.model_card.height.setValue(80.0)
    win.model_card._typed("height")
    settle(win)
    calls = []
    base = stub.optimize

    def spy(source, profile, **kw):
        calls.append((source, profile, kw))
        return base(source, profile, **kw)
    stub.optimize = spy
    win.b_opt_rerun.click()
    sh = win._opt_sheet
    assert wait(lambda: sh.job is None, 240)
    src, prof, kw = calls[-1]
    assert kw["target_height_mm"] == pytest.approx(0.080)
    assert np.allclose(np.asarray(src.vertices), np.asarray(win.model.origin.mesh.vertices))   # the original
    assert H.profile_key(prof) == H.profile_key(win.settings.state().prof)


# --------------------------------------------------------------------------- #
# A2 — one active profile
# --------------------------------------------------------------------------- #
def test_a2_sheet_optimizer_and_diagnoses_get_the_same_profile(win, stub, monkeypatch):
    from ajslice.gui import optimizer as OPT
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    win.settings.set_values({"critical_angle_deg": 40.0, "arc_diameter_um": 30.0, "layer_height_um": 2.0})
    seen = {}
    base_opt, base_diag = stub.optimize, stub.diagnose

    def opt(source, profile, **kw):
        seen["optimize"] = OPT.profile_values(profile)
        return base_opt(source, profile, **kw)

    def diag(res):
        seen.setdefault("diagnose", []).append(OPT.profile_values(res.plan.profile))
        return base_diag(res)
    stub.optimize, stub.diagnose = opt, diag
    sliced_mushroom(win)
    assert wait(lambda: win.ps.reasons is not None, 60)            # the slice's background diagnosis
    win.open_optimizer()
    sh = win._opt_sheet
    header = OPT.profile_values(win.settings.state().prof)
    assert header == ("300", 30.0, 2.0, 40.0)
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert sh.prof_line.text() == "300 · arc diameter 30 µm · layer 2 µm · critical 40°"
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: (seen.__setitem__(
        "optimize", OPT.profile_values(profile)), [])[1])          # no candidate → the envelope diagnosis runs too
    sh.height.setValue(60.0)
    sh.start()
    assert wait(lambda: sh.job is None, 240)
    assert seen["optimize"] == header
    assert all(v == header for v in seen["diagnose"]), seen["diagnose"]   # the slice's AND the envelope's
    assert len(seen["diagnose"]) >= 2


def test_a2_change_in_the_sheet_and_on_the_joint_page_changes_the_header(win, stub):
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    sh.prof_change.click()
    assert sh.prof_edit.isVisible()
    f = sh.prof_fields["critical_angle_deg"]
    f.setValue(47.0)
    f.valueEdited.emit(47.0)
    pump(0.05)
    assert float(win.settings.state().prof.critical_angle_deg) == pytest.approx(47.0)
    assert "critical 47°" in sh.prof_line.text()
    i = sh.preset.findData("300-LFP")
    sh.preset.setCurrentIndex(i)
    sh.preset.activated.emit(i)
    pump(0.05)
    assert str(win.settings.nozzle()) == "300-LFP" and "300-LFP" in sh.prof_line.text()
    sh.close_sheet()
    # the joint page shows the header's preset; a pick there changes the header
    win.set_source("param")
    card = win.struct_card
    card.kind.set_current("joint", emit=True)
    pump(0.05)
    assert card.jc_preset.currentData() == "300-LFP" and "the active profile" in card.jc_note.text()
    j = card.jc_preset.findData("300")
    card.jc_preset.setCurrentIndex(j)
    card.jc_preset.activated.emit(j)
    pump(0.05)
    assert str(win.settings.nozzle()) == "300" and card.jc_preset.currentData() == "300"


# --------------------------------------------------------------------------- #
# the 0-FAIL gate
# --------------------------------------------------------------------------- #
def test_the_sheet_never_shows_a_failing_candidate(win, stub, monkeypatch):
    sliced_mushroom(win)
    base = stub.optimize

    class Run(list):
        reasons = ["Nothing reached 0 failing layers at 60 µm: the cap is wider than the stem. A taller part (≈ 140 µm) "
                   "or allowing removal would work."]
        notes = ["Solid legs: stopped — over budget"]

    def failing(source, profile, **kw):
        cs = base(source, profile, **kw)
        for c in cs:
            c.metrics.fail_layers = max(1, int(c.metrics.fail_layers))
        return Run(cs)
    monkeypatch.setattr(stub, "optimize", failing)
    win.open_optimizer()
    sh = win._opt_sheet
    sh.height.setValue(60.0)
    sh.start()
    assert wait(lambda: sh.job is None, 240)
    pump(0.1)
    assert not sh.candidates or all(OPT_fail(c) == 0 for c in sh.candidates)
    assert sh.pages.currentIndex() == 0 and sh.empty.isVisible()
    from PySide6.QtWidgets import QLabel
    txt = " ".join(w.text() for w in sh.empty.findChildren(QLabel) if w.isVisibleTo(sh.empty))
    assert "Nothing reached 0 failing layers" in txt and "not shown" in txt


def OPT_fail(c) -> int:
    from ajslice.gui.optimizer import candidate_fail_layers
    return candidate_fail_layers(c)


# --------------------------------------------------------------------------- #
# A4 — Watch it print
# --------------------------------------------------------------------------- #
def test_a4_schedule_clock_and_signatures_qt_free():
    sched = PB.frame_schedule([(3, 100.0), (4, 50.0)], 30.0)
    assert sched[0] == (3, 0.0) and (3, 100.0) in sched and sched[-1] == (4, 50.0)
    k4 = [s for k, s in sched if k == 4]
    assert k4[0] == pytest.approx(20.0)                     # the 20 µm left over carries into the next layer
    assert PB.ticks_due(0.0) == 1 and PB.ticks_due(0.033) == 1 and PB.ticks_due(0.2) == 6
    assert PB.ticks_due(60.0) == PB.MAX_CATCHUP_TICKS
    assert PB.SPEEDS[0] == 0.5 and PB.SPEEDS[-1] == 16 and PB.nearest_speed(64) == 16
    a = [PB.PStroke(0, "path", "A", np.array([[0, 0], [10, 0]]), 50.0)]
    b = [PB.PStroke(0, "travel", "", np.array([[5, 5], [0, 0]]), 0.0)] + a
    assert PB.layer_signature(a) == PB.layer_signature(b)    # travel in differs, the print is the same


def make_ws(plan, *, gl=None, size=(1400, 860)):
    from PySide6.QtWidgets import QApplication
    from ajslice.gui.workspace import Workspace
    ws = Workspace(gl=gl, persist=False)
    ws.resize(*size)
    ws.show()
    st = H.plan_status_for(plan)
    ws.show_plan(plan, st["statuses"], ranges=st["ranges"])
    QApplication.processEvents()
    return ws


@pytest.fixture
def grid_plan():
    from ajslice.generators import pillar_grid
    from ajslice.rules.constraints import run_all_checks
    prof = H.build_profile(300, {})
    g = pillar_grid(prof, 220, 0.4, 2, col_angles_deg=[90, 75, 60], name="WatchGrid")    # 220 layers
    run_all_checks(g)
    return g


def test_a4_watch_plays_layer_after_layer_and_the_controls(qapp, grid_plan):
    ws = make_ws(grid_plan, gl=False)
    try:
        assert ws.nav.watch_btn.isVisible() and ws.nav.watch_btn.text() == "Watch it print"
        ws.set_layer(10)
        ws.watch(True)
        assert ws.print_mode() and ws._pplaying and ws.nav.watch_btn.text() == "Stop watching"
        ws.print_play(False)
        ks = [ws.print_state()["k"]]
        ws._pplaying = True
        for _ in range(4000):
            ws._print_tick()
            if ws.print_state()["k"] != ks[-1]:
                ks.append(ws.print_state()["k"])
            if len(ks) >= 6:
                break
        assert ks == list(range(10, 16)), ks                   # one layer after the next
        ws.print_play(False)
        k = ws.print_state()["k"]
        ws.print_step_layer()
        assert ws.print_state()["k"] == k + 1 and ws.print_state()["s_um"] == 0.0
        ws.set_watch_end(k + 1)                                 # a chosen range ends there
        ws.print_seek(1.0)
        ws._pplaying = True
        ws._print_tick()
        assert not ws._pplaying and ws.print_state()["k"] == k + 1
        # the clock catches up: a late frame moves the marker n ticks (frames dropped, never fallen behind)
        ws.set_skip_repeats(False)
        ws.print_seek(0.0)
        s0 = ws._ps
        ws._pplaying = True
        import time as _t
        ws._plast = _t.monotonic() - 0.2                       # 200 ms late = 6 ticks
        ws._print_timer()
        assert ws.frames_dropped >= 5
        assert ws._ps - s0 == pytest.approx(min(ws._ptl.total, 6 * PB.step_um(ws.um_per_px(), ws._pspeed)), rel=1e-6) \
            or ws.print_state()["k"] != k + 1
        # Esc stops; P starts watching again
        ws._sc["esc"].activated.emit()
        assert not ws.print_mode() and ws.nav.watch_btn.text() == "Watch it print"
        ws._sc["print"].activated.emit()
        assert ws.print_mode() and ws._pplaying
        ws.stop_watch()
    finally:
        ws.close()


def test_a4_skip_repeated_layers_plays_a_run_once_then_jumps(qapp):
    from ajslice.generators import pillar_grid
    from ajslice.rules.constraints import run_all_checks
    prof = H.build_profile(300, {})
    g = pillar_grid(prof, 40, 0.4, 1, col_angles_deg=[90, 90], name="Vertical")   # every layer prints the same
    run_all_checks(g)
    ws = make_ws(g, gl=False)
    try:
        ws.set_layer(0)
        ws.set_print_mode(True)
        ws.set_skip_repeats(True)
        assert ws.printbar.skip.isChecked()
        ws.print_seek(1.0)
        ws._pplaying = True
        ws._print_tick()
        st = ws.print_state()
        assert st["k"] == g.n_layers - 1 and st["layers_skipped"] >= g.n_layers - 2   # one run, played once
        ws.set_skip_repeats(False)
        ws.set_layer(0)
        ws.print_seek(1.0)
        ws._pplaying = True
        ws._print_tick()
        assert ws.print_state()["k"] == 1                      # without it: the next layer
    finally:
        ws.close()


def test_a4_the_3d_layer_equals_the_2d_layer_at_every_paint(qapp, grid_plan):
    """A screen recording: at k 213 the 3D showed deposits only up to about k 120. On a 220-layer plan, played in
    Split for real (timer, GL), every frame the build-up paints shows the 2D view's layer (within one)."""
    from ajslice.gui import view3d as V3
    if not V3.gl_status().ok:
        pytest.skip("needs OpenGL (run under Xvfb)")
    import time as _t
    from PySide6.QtWidgets import QApplication
    ws = make_ws(grid_plan, gl=None)
    try:
        ws.set_mode("split")
        ws.set_layer(150)
        QApplication.processEvents()
        paints = []
        bv = ws.build_view
        orig = bv.current.paint

        def paint():
            orig()
            paints.append((int(bv.k), int(ws.layer_view.k)))
        bv.current.paint = paint
        ws.set_print_speed(16)
        ws.watch(True)
        t0 = _t.monotonic()
        while _t.monotonic() - t0 < 6.0 and ws._pplaying:
            QApplication.processEvents()
            _t.sleep(0.002)
        assert len(paints) >= 5, paints
        assert max(abs(a - b) for a, b in paints) <= 1, paints
        assert ws.print_state()["k"] > 150                      # it really moved up the stack
        assert ws.print_state()["layer_3d"] == ws.print_state()["layer_2d"]
    finally:
        ws.close()


def test_a4_save_as_video_writes_the_right_number_of_frames(qapp, grid_plan, tmp_path):
    import imageio.v2 as iio
    from ajslice.gui import video as V
    ws = make_ws(grid_plan, gl=False, size=(1000, 700))
    try:
        ws.set_mode("layer")
        cfg = V.VideoSettings(k0=0, k1=3, width=320, height=240, fps=10, speed=16, fmt="mp4", view="layer",
                              skip=False)
        layers = V.measure_layers(grid_plan, 0, 3, False)
        r = V.Renderer(ws, cfg, tmp_path / "w.mp4")
        n = r.begin(layers)
        while r.step():
            pass
        out = r.finish()
        assert out is not None and out.is_file() and not (tmp_path / "w.part.mp4").exists()
        rd = iio.get_reader(str(out))
        assert rd.count_frames() == n == len(r.frames) and n > 4
        rd.close()
        assert ws.mode() == "layer"                             # the panes are put back
        # GIF, the same frames
        cfg.fmt = "gif"
        got = V.render_video(ws, cfg, tmp_path / "w.gif")
        assert got is not None and len(list(iio.get_reader(str(got)))) == n
        # Cancel leaves nothing
        r = V.Renderer(ws, V.VideoSettings(k0=0, k1=3, width=320, height=240, fps=10, speed=16, view="layer"),
                       tmp_path / "c.mp4")
        r.begin(layers)
        r.step()
        r.cancelled = True
        assert r.finish() is None and not list(tmp_path.glob("c*"))
        # the sheet: the frame count before the render
        sh = ws.save_video_dialog()
        assert sh is not None and sh.isVisible()
        sh.layers_now()
        sh._show_estimate()
        assert "frames" in sh.estimate.text()
        sh.close_sheet()
    finally:
        ws.close()


# --------------------------------------------------------------------------- #
# A5 — layers / height on the parametric cards
# --------------------------------------------------------------------------- #
def test_a5_layers_height_name_and_the_passes_mirror(win):
    win.set_source("param")
    card = win.struct_card
    card.kind.set_current("pad", emit=True)
    pump(0.05)
    card.pad_layers.setValue(8)
    card._layers_edited("pad")
    pump(0.05)
    assert int(win.settings.state().passes) == 8                         # Settings › Passes mirrors the card
    assert card.params()["name"] == "Pad_2D_4mm_x8" and card.params()["layers"] == 8
    h = float(win.settings.state().prof.layer_height_um)
    assert card.pad_tall.text() == f"≈ {8 * h:,.4g} µm tall at {h:g} µm per layer"
    assert card.pad_height.value() == pytest.approx(8 * h)
    card.pad_height.setValue(10 * h + 0.4)                               # a height → whole layers
    card._height_edited("pad")
    pump(0.05)
    assert card.layers() == 10 and int(win.settings.state().passes) == 10
    win.settings.set_passes(16)                                          # and the other way round
    pump(0.05)
    assert int(card.pad_layers.value()) == 16 and int(card.wavy_layers.value()) == 16
    est = card.shape_estimate_now()
    assert est.get("name") == "Pad_2D_4mm_x16" and est.get("features", 0) > 0 and est.get("seconds")
    assert card._est_lbl["pad"].isVisible() and "(est.)" in card._est_lbl["pad"].text()  # v1.2 (2026-11-05): was (ours)
    win.generate()
    settle(win)
    # v1.1 (merged after this test was written): a rotated pad draws each layer (16 layers, passes 1);
    # rotate 0 keeps v1.0's one layer printed 16 times. Either way the plan prints 16 layers.
    from ajslice.gui import param_panel as PP
    plan = win.ps.plan
    assert plan.name == "Pad_2D_4mm_x16" and plan.n_layers * max(1, int(plan.passes)) == 16
    assert (plan.n_layers, int(plan.passes)) == ((16, 1) if PP.pad_rotate_kw() else (1, 16))


def test_a5_rotation_row_only_with_the_generators_keyword(win, monkeypatch):
    from ajslice import generators as G
    from ajslice.gui import param_panel as PP
    assert win.struct_card.pad_rot_row.isHidden() == (PP.pad_rotate_kw() is None)
    real = G.pad_2d
    seen = []

    def pad(diameter_mm, passes, profile, pitch_mm=0.1, step_deg=3.0, name=None, outline=True, pitch=None,
            rotate_deg=137.5):
        seen.append(rotate_deg)
        return real(diameter_mm, passes, profile, pitch_mm=pitch_mm, step_deg=step_deg, name=name, outline=outline,
                    pitch=pitch)
    monkeypatch.setattr(G, "pad_2d", pad)
    assert PP.pad_rotate_kw() == "rotate_deg" and PP.pad_rotate_default() == pytest.approx(137.5)
    card = PP.StructureCard(save=lambda *a, **k: None, open_file=lambda *a, **k: None, toast=lambda *a, **k: None)
    assert not card.pad_rot_row.isHidden() and card.pad_rot.value() == pytest.approx(137.5)
    # v1.3 fix round (2026-11-07), pinned wording changed: plainer. Was: "Moves the shutter start / stop so it never
    # stacks."
    assert card.pad_rot_why.text() == "Offsets each layer's start so seams don't stack."
    card.pad_rot.setValue(90.0)
    prm = card.params()
    assert prm["rotate"] == pytest.approx(90.0)
    PP.generate("pad", dict(prm, layers=4), win.settings.state().prof, 4, None)
    assert seen and seen[-1] == pytest.approx(90.0)
    card.deleteLater()


# --------------------------------------------------------------------------- #
# A7 — the jointed design is visibly jointed
# --------------------------------------------------------------------------- #
def test_a7_design_helpers_on_a_synthetic_link_pair():
    prof = H.build_profile(300, {})
    j = link_pair_candidate(prof)
    s = link_pair_candidate(prof, fused=True)
    assert D.design_label(j) == "Jointed (1 of 1 link move)" and D.design_label(s) == "Solid body (links fused)"
    links = D.links_of(j)
    assert len(links) == 1 and links[0].moves and links[0].text == "joint (chevron, 100 µm open)"
    rep = OpReport(op="articulate_chevron", details=[
        "link 1: chevron joint (body 1 arches over body 2, interlock) — captures the tongue",
        "link (bodies 3 / 4 before fusing): fused — the arch is too short to capture its tongue at 4.1 mm wide; the two "
        "parts print as one rigid piece"])
    c2 = Candidate(name="x", intent="preserve", ops=[rep], stack=j.stack)
    ls = D.links_of(c2)
    assert [ln.moves for ln in ls] == [True, False]
    assert ls[1].text == "fused — the arch is too short to capture its tongue at 4.1 mm wide"
    assert D.design_label(c2) == "Jointed (1 of 2 links move)"
    # The structured records win when present
    rep.params["links"] = [{"style": "bracket", "moves": True, "gap_um": 90, "k": 7},
                           {"moves": False, "reason": "too short", "size_mm": 1.2}]
    ls = D.links_of(c2)
    assert ls[0].text == "joint (bracket, 90 µm open)" and ls[0].k == 7
    assert ls[1].text == "fused — too short (it joints at ≈ 1.2 mm)"
    ks = D.joint_layers(j)
    assert ks and ks[0][1] == pytest.approx(100.0, abs=0.5)
    items, gap = D.layer_bodies(j, ks[0][0])
    assert len({b for b, _ in items}) == 2 and gap[2] == pytest.approx(100.0, abs=0.5)
    fc, legend = D.body_face_rgba(j.mesh, "dark")
    assert fc is not None and len(fc) == len(j.mesh.faces) and [e[2] for e in legend] == ["body 1", "body 2"]
    from ajslice.gui import tokens as T
    pal = T.palette("dark")
    status = {D._hex(T.rgbaf(pal[k], 1.0)) for k in ("accent", "ok", "warn", "fail", "info")}
    assert not status & {D._hex(c) for c in D.body_colors(6, "dark")}    # never a status colour, never the accent
    assert D.n_shells(j.mesh) == 2


def test_a7_compare_panes_label_colour_and_show_the_gap_and_use_keeps_the_bodies(win, stub, monkeypatch):
    sliced_mushroom(win)
    prof = win.settings.state().prof
    j, s = link_pair_candidate(prof), link_pair_candidate(prof, fused=True)
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [j, s])
    sh = run_sheet(win)
    titles = [p.title.text() for p in sh.panes[1:]]
    assert titles == ["A · Jointed (1 of 1 link move)", "B · Solid body (links fused)"], titles
    pj = sh.panes[1]
    assert pj.md_bodies is not None and pj.heat_btn.current() == "bodies"
    assert pj.links and pj.links[0].moves and pj.section is not None
    assert pj.section.gap[2] == pytest.approx(100.0, abs=0.5)
    from ajslice.gui.widgets import StatusLine
    assert any("Link 1: joint" in w.text() for w in pj.findChildren(StatusLine))
    # Use: the bodies keep their colours in the Model view; Show a joint goes to the gap in Layer 2D
    pj.use.click()
    pump(0.3)
    settle(win)
    win.ws.set_mode("model")
    pump(0.05)
    md = win.ws.md
    assert md is not None and md.face_rgba is not None and [e[2] for e in md.legend] == ["body 1", "body 2"]
    assert win.b_opt_joint.isVisible()
    win.b_opt_joint.click()
    pump(0.1)
    assert win.ws.mode() == "layer" and win.ws.layer() == D.joint_layers(j)[0][0]
    # Export: the STL keeps both bodies (C's per_body when present; else the stack mesh, two shells here)
    calls = []
    import ajslice.optimize.stack as ST
    real = ST.stack_to_mesh

    def per_body(stack, *, circular_segments=ST.PILLAR_SEGMENTS, per_body=False):
        calls.append(per_body)
        return real(stack, circular_segments=circular_segments)
    monkeypatch.setattr(ST, "stack_to_mesh", per_body)
    mesh, how = D.design_mesh(j)
    assert how == "per_body" and calls == [True] and D.n_shells(mesh) == 2
    import trimesh
    import io
    back = trimesh.load(io.BytesIO(D.stl_bytes(mesh)), file_type="stl")
    assert len(back.split(only_watertight=False)) == 2


def test_v11_demos_are_registered():
    from ajslice.gui.demo import DEMOS
    assert {"watch", "pad_layers", "jointed", "jointed_use", "profile_change", "optimized"} <= set(DEMOS)
