"""
v0.8 builder Q2 — the workspace views (ajslice/gui/workspace.py, view2d.py, view3d.py, navigator.py, viewdata.py).

Plans: generators (pillar_grid with an ANGLE FAIL column, pad_2d), the calibration coupon (300-NMC) and one sliced
SYNTH fixture (SYNTH_cyl_tilt30_d60_h400.stl: a FAIL range).  Tests that draw OpenGL skip when no context can be made
(e.g. QT_QPA_PLATFORM=offscreen); run under `xvfb-run -a -s "-screen 0 2560x1440x24"` for the full set.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from ajslice.gui import style
    style.apply(app, "dark")
    return app


@pytest.fixture(scope="module")
def gl_ok(qapp):
    from ajslice.gui import view3d as V3
    V3.set_gl_status(None)
    return V3.gl_status()


def need_gl(st):
    if not st.ok:
        pytest.skip(f"no OpenGL context here ({st.reason}) — run under xvfb-run for the 3D tests")


@pytest.fixture(scope="module")
def plans(qapp):
    from ajslice.gui.view_demo import build
    return {name: build(name) for name in ("pillars", "pad", "coupon")}


@pytest.fixture(scope="module")
def synth(qapp):
    from ajslice.gui.view_demo import build
    return build("synth")


@pytest.fixture(scope="module")
def bowl(qapp):
    """SYNTH_bowl30_w50_h100: a 30° bowl wall — SUPPORT layers with overhang spots (sliced once, ~6 s)."""
    from ajslice.gui.view_demo import REPO, _sliced, profile_300
    from ajslice.pipeline import slice_stl
    return _sliced(slice_stl(REPO / "fixtures" / "synthetic" / "SYNTH_bowl30_w50_h100.stl", profile_300(), workers=1))


def make_ws(gl=None, size=(1280, 800)):
    from ajslice.gui.workspace import Workspace
    ws = Workspace(gl=gl, persist=False)
    ws.resize(*size)
    ws.show()
    QtWidgets.QApplication.processEvents()
    return ws


def load(ws, d):
    from ajslice.gui.view_demo import load_into
    load_into(ws, d)
    QtWidgets.QApplication.processEvents()


def first_fail(d):
    """The first layer whose status is FAIL (a failure range can start on a WARN layer)."""
    return next(int(s.k) for s in d["statuses"] if str(getattr(s.severity, "value", s.severity)) == "fail")


# --------------------------------------------------------------------------- #
# the contract
# --------------------------------------------------------------------------- #
def test_contract_is_met(qapp):
    from ajslice.gui.contracts import check_workspace
    ws = make_ws(gl=False)
    assert check_workspace(ws) == []
    assert ws.mode() == "model" and ws.layer() == 0
    ws.close()


def test_empty_state_actions_and_drop(qapp, tmp_path):
    ws = make_ws(gl=False)
    got = []
    ws.openRequested.connect(lambda: got.append("open"))
    ws.parametricRequested.connect(lambda: got.append("gen"))
    ws.fileDropped.connect(lambda p: got.append(("drop", p)))
    ws.show_empty()
    assert ws.empty.isVisible() and not ws.nav.isVisible() and not ws.toolbar.isVisible()
    ws.empty.open_btn.click()
    ws.empty.gen_btn.click()
    QTest.mouseDClick(ws.empty, Qt.MouseButton.LeftButton)
    assert got == ["open", "gen", "open"]
    # a drop of a mesh file anywhere on the workspace; other files are refused
    f = tmp_path / "part.STL"
    f.write_bytes(b"solid x\nendsolid x\n")
    other = tmp_path / "notes.txt"
    other.write_text("x")
    for path, ok in ((other, False), (f, True)):
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
        enter = QtGui.QDragEnterEvent(QtCore.QPointF(50, 50), Qt.DropAction.CopyAction, mime,
                                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        ws.dragEnterEvent(enter)
        assert enter.isAccepted() is ok
        if ok:
            assert ws.drop.isVisible() and "part.STL" in ws.drop.text
            drop = QtGui.QDropEvent(QtCore.QPointF(50, 50), Qt.DropAction.CopyAction, mime,
                                    Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            ws.dropEvent(drop)
    assert got[-1] == ("drop", str(f)) and not ws.drop.isVisible()
    ws.close()


# --------------------------------------------------------------------------- #
# show_plan / layers / modes on every plan kind
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["pillars", "pad", "coupon"])
def test_show_plan_layers_and_modes(qapp, plans, name):
    d = plans[name]
    ws = make_ws(gl=False)
    modes, layers = [], []
    ws.modeChanged.connect(modes.append)
    ws.layerChanged.connect(layers.append)
    load(ws, d)
    n = d["plan"].n_layers
    assert ws.mode() == "split" and modes[-1] == "split"          # the first plan → split
    assert ws.layer() == 0 and ws.nav.isVisible() and not ws.empty.isVisible()
    assert all(ws.mode_btns[m].isEnabled() for m in ("build", "layer", "split"))
    assert not ws.mode_btns["model"].isEnabled()                   # a generated plan has no model
    layers.clear()
    ws.set_layer(10 ** 6)
    assert ws.layer() == n - 1 and layers == ([n - 1] if n > 1 else [])
    ws.set_layer(n - 1)
    assert layers == ([n - 1] if n > 1 else [])                    # no signal without a change
    ws.set_layer(-5)
    assert ws.layer() == 0
    ws.set_mode("layer")
    assert ws.mode() == "layer" and ws.layer_view.isVisible()
    ws.set_mode("model")                                           # nothing to show: ignored
    assert ws.mode() == "layer"
    with pytest.raises(ValueError):
        ws.set_mode("4D")
    # re-showing the same plan keeps the layer and the mode
    ws.set_layer(min(3, n - 1))
    ws.show_plan(d["plan"], d["statuses"], ranges=d["ranges"], explain=d["explain"], keep_layer=True)
    assert ws.layer() == min(3, n - 1) and ws.mode() == "layer"
    ws.clear_plan()
    assert not ws.nav.isVisible() and ws.empty.isVisible()
    ws.close()


def test_sliced_fixture_failures_strip_and_readout(qapp, synth):
    d = synth
    ws = make_ws(gl=False)
    load(ws, d)
    assert ws.mode_btns["model"].isEnabled()                       # a sliced part has its model
    fails = [r for r in d["ranges"] if str(getattr(r.severity, "value", r.severity)) == "fail"]
    assert fails, "the SYNTH tilt-30 fixture must have a FAIL range"
    # next failure from layer 0 goes to the first range that starts after it; previous goes back
    ws.set_layer(0)
    starts = sorted({int(r.k0) for r in d["ranges"]})
    nxt = next((s for s in starts if s > 0), None)
    ws.nav.next_failure()
    assert ws.layer() == (nxt if nxt is not None else 0)
    k = ws.layer()
    ws.nav.prev_failure()
    prev = max((s for s in starts if s < k), default=None)
    assert ws.layer() == (prev if prev is not None else k)
    # the strip: a click goes to the layer under it; the tooltip names the status
    strip = ws.nav.strip
    k_fail = first_fail(d)
    r = strip.track()
    x = r.left() + (k_fail + 0.5) / ws.pd.n * r.width()
    QTest.mouseClick(strip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QtCore.QPoint(int(x), 6))
    assert abs(ws.layer() - k_fail) <= max(1, ws.pd.n // int(r.width()) + 1)
    ws.set_layer(k_fail)
    assert "FAIL" in strip.tooltip_at(x)
    assert "FAIL" in ws.nav.readout.text() and "µm" in ws.nav.readout.text()
    ws.close()


def test_keyboard(qapp, synth):
    ws = make_ws(gl=False)
    load(ws, synth)
    ws.activateWindow()
    ws.setFocus()
    QTest.qWaitForWindowActive(ws, 2000)
    if QtWidgets.QApplication.activeWindow() is not ws:
        pytest.skip("the window cannot be activated on this platform (shortcuts need an active window)")
    n = ws.pd.n

    def key(k, mod=Qt.KeyboardModifier.NoModifier):
        QTest.keyClick(ws, k, mod)
        QtWidgets.QApplication.processEvents()

    ws.set_layer(20)
    key(Qt.Key.Key_Right)
    assert ws.layer() == 21
    key(Qt.Key.Key_Left)
    assert ws.layer() == 20
    key(Qt.Key.Key_PageUp)
    assert ws.layer() == 30
    key(Qt.Key.Key_PageDown)
    assert ws.layer() == 20
    key(Qt.Key.Key_End)
    assert ws.layer() == n - 1
    key(Qt.Key.Key_Home)
    assert ws.layer() == 0
    nxt = ws.pd.neighbour_failures(0)[1]
    key(Qt.Key.Key_F)                                                    # contracts.py: F = next failure
    assert ws.layer() == (nxt if nxt is not None else 0)
    if nxt is not None:
        prv = ws.pd.neighbour_failures(ws.layer())[0]
        key(Qt.Key.Key_F, Qt.KeyboardModifier.ShiftModifier)           # Shift+F = previous failure
        assert ws.layer() == (prv if prv is not None else nxt)
    for i, m in enumerate(("model", "build", "layer", "split"), 1):
        key(getattr(Qt.Key, f"Key_{i}"))
        assert ws.mode() == m
    key(Qt.Key.Key_Space)
    assert ws.nav.playing
    key(Qt.Key.Key_Space)
    assert not ws.nav.playing
    ws.layer_view.vb.scaleBy((0.2, 0.2))
    key(Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)             # fit
    (x0, x1), _ = ws.layer_view.vb.viewRange()
    assert x1 - x0 >= (ws.pd.bounds_um[1] - ws.pd.bounds_um[0]) * 0.99
    ws.close()


def test_play_steps_and_stops(qapp, plans):
    from ajslice.gui import viewdata as VD
    ws = make_ws(gl=False)
    load(ws, plans["pillars"])
    n = ws.pd.n
    assert ws.pd.play_stride() == 1 and n <= VD.PLAY_MAX_STEPS
    ws.set_layer(n - 3)
    ws.toggle_play()
    assert ws.nav.playing and ws.nav.timer.isActive()
    for _ in range(5):
        ws.nav._tick()
    assert ws.layer() == n - 1 and not ws.nav.playing
    ws.toggle_play()                                               # at the end: starts again from layer 0
    assert ws.layer() == 0 and ws.nav.playing
    ws.toggle_play()
    assert not ws.nav.playing
    ws.close()


# --------------------------------------------------------------------------- #
# the data layer (no display needed for these numbers)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["pillars", "pad", "coupon"])
def test_layer_geometry_matches_the_plan(qapp, plans, name):
    from ajslice.gui import viewdata as VD
    d = plans[name]
    plan = d["plan"]
    pd = VD.PlanData(plan, d["statuses"], d["ranges"])
    for k in sorted({0, plan.n_layers // 2, plan.n_layers - 1}):
        g = pd.layer(k)
        assert g.n_arcs == sum(1 for c in plan.columns if c.center_at(k) is not None)
        assert g.n_drops == sum(c.drops_at(k) for c in plan.columns)
        from ajslice.preview.frames import path_polyline
        assert g.n_paths == sum(1 for p in plan.paths if p.k == k and path_polyline(p).shape[0] >= 2)
        assert pd.z_um(k) == pytest.approx(k * plan.profile.layer_height_um)


@pytest.mark.parametrize("name", ["pillars", "coupon"])
def test_buildup_buffer_holds_every_deposit(qapp, plans, synth, name):
    from ajslice.gui import viewdata as VD
    for d in (plans[name], synth):
        pd = VD.PlanData(d["plan"], d["statuses"], d["ranges"], mesh=d.get("mesh"))
        bb = pd.buildup()
        for k in sorted({0, pd.n // 3, pd.n - 1}):
            s = bb.pick_stride(k)
            info = bb.info(k, s)
            if s == 1:                                         # nothing thinned: every planned deposit is there
                assert info["features"] == pd.expected_features(k)
                assert not info["thinned"] and "every" not in info["note"]
            _, _, offs = bb.buffer(s)
            assert info["vertices"] == int(offs[k]) + len(bb.layer_segments(k))
        assert bb.n_vertices == int(bb.layer_vertices.sum())


def test_buildup_thins_and_says_so(qapp, plans):
    from ajslice.gui import viewdata as VD
    d = plans["coupon"]
    pd = VD.PlanData(d["plan"], d["statuses"], d["ranges"])
    bb = pd.buildup()
    k = pd.n - 1
    budget = max(10, bb.below_vertices(k) // 3)                # force a stride
    s = bb.pick_stride(k, budget)
    assert s > 1 and bb.below_vertices(k, s) <= budget
    info = bb.info(k, s)
    # v1.6 work-package (review G14 / "k" becomes "layer", 2026-11-10), pinned wording changed. Was: "every {s}th layer below k"
    # v1.6 work-package (coordinator 2026-11-11, item 9: "every 3th layer" — fix the ordinal), the ordinal is the stride's own
    # ("2nd", "3rd", "4th"). Was: f"every {s}th layer below this one"
    assert info["thinned"] and f"every {VD.ordinal(s)} layer below this one" in info["note"] and "unchanged" in info["note"]


def test_print_order_is_the_lsp_order(qapp, plans):
    from ajslice.gui import viewdata as VD
    from ajslice.lisp.order import layer_entities, plan_start
    d = plans["coupon"]
    plan = d["plan"]
    pd = VD.PlanData(plan, d["statuses"], d["ranges"])
    # walk like lisp.emit: the head position carries from layer to layer
    start = plan_start(plan)
    pos = start
    for k in range(0, 4):
        ents, travel, pos = layer_entities(plan, k, order=plan.order, start=start, pos=pos)
        o = pd.order(k)
        assert o["n"] == len(ents) and o["travel_mm"] == pytest.approx(travel)
        assert [e.start for e in o["entities"]] == [e.start for e in ents]
        assert len(o["legs"]) == len(ents)


# --------------------------------------------------------------------------- #
# the 2D layer view
# --------------------------------------------------------------------------- #
def test_layer_view_content_and_options(qapp, synth):
    ws = make_ws(gl=False)
    load(ws, synth)
    ws.set_mode("layer")
    k = first_fail(synth)
    ws.set_layer(k)
    ws._explain_timer.stop()
    ws._fetch_explain()
    lv = ws.layer_view
    assert lv.k == k
    assert lv._marks, "a FAIL layer draws its flags as ×"
    assert any(l["role"] == "code" for l in lv._labels)
    leg = [e[2] for e in lv.legend.entries]
    assert any("flag on this layer" in t for t in leg)
    n0 = len(lv.group.childItems())
    # each toggle does something visible
    ws.set_option("order", True)
    assert lv.ogroup.childItems() or lv._omarks
    assert "print order" in lv.caption.text()
    ws.set_option("bead", True)
    assert len(lv.group.childItems()) > n0
    assert any(not it.pen().isCosmetic() for it in lv.group.childItems()
               if isinstance(it, QtWidgets.QGraphicsPathItem) and it.pen().style() != Qt.PenStyle.NoPen) or \
        any(it.brush().style() != Qt.BrushStyle.NoBrush for it in lv.group.childItems()
            if isinstance(it, QtWidgets.QGraphicsPathItem))
    ws.set_option("below", False)
    assert not any(e[2].endswith("(below)") for e in lv.legend.entries)
    ws.set_option("ruler", True)
    lv.set_ruler((0.0, 0.0), (30.0, 40.0))
    assert lv.ruler_length_um() == pytest.approx(50.0)
    assert any(l["role"] == "ruler" and "50" in l["text"] for l in lv.screen.labels)
    ws.set_option("ruler", False)
    assert lv.ruler is None
    ws.set_option("cursor", True)
    vb = lv.vb
    sp = vb.mapViewToScene(QtCore.QPointF(10.0, -20.0))
    lv._mouse_moved(sp)
    assert "µm" in lv.readout.text() and "10" in lv.readout.text()
    ws.close()


def test_explain_overlays_on_a_flagged_layer(qapp, bowl):
    """The explanation's spots, numbered, and the reach limit — fetched lazily, cached by k."""
    from ajslice.gui import viewdata as VD
    d = bowl
    pd = VD.PlanData(d["plan"], d["statuses"], d["ranges"], mesh=d["mesh"], explain=d["explain"])
    calls = []
    fn = pd._explain_fn
    pd._explain_fn = lambda k: (calls.append(k), fn(k))[1]
    ks = [k for k in range(pd.n) if pd.sev[k] in ("warn", "fail")]
    found = None
    for k in ks[:40]:
        ex = pd.explain(k)
        if ex and ex["ex"].spots:
            found = k
            break
    assert pd.explain(ks[0]) is pd.explain(ks[0]) and calls.count(ks[0]) == 1     # cached
    ok = [k for k in range(pd.n) if pd.sev[k] == "ok"]
    if ok:
        assert pd.explain(ok[0]) is None                         # ok layers are not explained
    assert found is not None, "the 30° bowl has overhang spots"
    from ajslice.gui.view2d import LayerView
    lv = LayerView()
    lv.resize(700, 600)
    lv.set_plan(pd)
    lv.set_layer(found)
    lv.set_explain(pd.explain(found))
    nums = [l["text"] for l in lv._xlabels if l["role"] == "spot"]
    assert nums == [str(i) for i in range(1, len(pd.explain(found)["ex"].spots) + 1)]
    assert any("overhang spot" in e[2] for e in lv.legend.entries)
    if pd.reach_limit(found, pd.explain(found)["ex"]) is not None:
        assert any("reach limit" in e[2] for e in lv.legend.entries)
        assert "reach limit" in lv.caption.text()


def test_nothing_printed_message(qapp, plans):
    """A layer with no deposits says so in the middle of the view."""
    from ajslice.gui import viewdata as VD
    from ajslice.gui.view2d import LayerView
    from ajslice.model import SliceLayer
    from shapely.geometry import Polygon
    d = plans["pillars"]
    plan = d["plan"]
    plan.layers = [SliceLayer(k, k * plan.profile.layer_height_mm) for k in range(plan.n_layers + 2)]
    plan.layers[-1].dropped_polygons = [Polygon([(0, 0), (0.01, 0), (0.01, 0.01)])]
    try:
        pd = VD.PlanData(plan, [], [])
        lv = LayerView()
        lv.resize(600, 500)
        lv.set_plan(pd)
        lv.set_layer(pd.n - 1)
        assert not pd.layer(pd.n - 1).has_deposits and pd.layer(pd.n - 1).n_dropped == 1
        assert lv.message.isVisibleTo(lv) and "Nothing printed" in lv.message.text()
        assert any("not printed" in e[2] for e in lv.legend.entries)
    finally:
        plan.layers = []


# --------------------------------------------------------------------------- #
# busy, theme, PNG
# --------------------------------------------------------------------------- #
def test_busy_theme_and_png(qapp, plans):
    ws = make_ws(gl=False)
    load(ws, plans["coupon"])
    ws.set_busy("Slicing — layer 120 of 375")
    assert ws.busy.isVisible() and "Slicing" in ws.busy.label.text()
    assert ws.busy.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)   # non-blocking
    ws.set_busy(None)
    assert not ws.busy.isVisible()
    qss_dark = ws.styleSheet()
    ws.set_theme("light")
    assert ws.styleSheet() != qss_dark and ws.layer_view.pal["text"] != ws.nav.strip.pal["bg_app"]
    assert ws.layer_view.theme == "light" and ws.nav.strip.pal is not None
    ws.set_theme("dark")
    png = ws.grab_png("layer", size=(400, 300))
    img = QtGui.QImage.fromData(png, "PNG")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and (img.width(), img.height()) == (400, 300)
    assert ws.mode() == "split"                                    # grabbing another mode restores the mode
    png2 = ws.grab_png()
    assert QtGui.QImage.fromData(png2, "PNG").width() > 0
    with pytest.raises(ValueError):
        ws.set_theme("sepia")
    ws.close()


# --------------------------------------------------------------------------- #
# OpenGL: views, and the fallback in both failure cases
# --------------------------------------------------------------------------- #
def test_no_gl_context_fallback(qapp, synth):
    """(a) No context can be made: the 3D panes show the sentence, the 2D view works fully, nothing raises."""
    from ajslice.gui import view3d as V3
    saved = V3._GL_STATUS
    V3.set_gl_status(V3.GLStatus(False, "simulated: no OpenGL"))
    try:
        ws = make_ws()
        assert isinstance(ws.model_view, V3.GLFallback) and isinstance(ws.build_view, V3.GLFallback)
        load(ws, synth)
        assert "OpenGL 2.1" in ws.build_view.msg.text() and "2D layer view still works" in ws.build_view.msg.text()
        ws.set_mode("build")
        assert ws.build_view.isVisible()
        ws.set_mode("layer")
        ws.set_layer(first_fail(synth))
        assert ws.layer_view._marks
        assert QtGui.QImage.fromData(ws.grab_png("split"), "PNG").width() > 0
        assert not ws.groups["camera"].isVisible()                 # no 3D tools without 3D
        ws.close()
    finally:
        V3.set_gl_status(saved)


def test_gl_views_draw_the_plan(qapp, gl_ok, synth):
    need_gl(gl_ok)
    ws = make_ws(size=(1400, 900))
    load(ws, synth)
    bv, mv = ws.build_view, ws.model_view
    k = first_fail(synth)
    ws.set_layer(k)
    QtWidgets.QApplication.processEvents()
    img = QtGui.QImage.fromData(ws.grab_png("split"), "PNG")
    assert img.width() > 0
    assert bv.bb is not None and bv.k == k
    s = bv.stride
    _, _, offs = bv.bb.buffer(s)
    assert bv.below.drawn() == int(offs[k])                      # a prefix of one buffer, no rebuild
    assert bv.info["features"] == ws.pd.expected_features(k)
    # v1.3 (item 3) wrote the layer height "(est.)" in the app ('(ours)' in files, '(est.)' in the app); this GL-only
    # check still looked for "[ASSUMED]" (coordinator, 2026-11-11)
    assert "layers 0–" in bv.caption.text() and "(est.)" in bv.caption.text()
    # the camera keeps its angle while k moves
    for c in ("iso", "top", "front", "right"):
        ws.set_camera(c)
        assert (bv.opts["elevation"], bv.opts["azimuth"]) == __import__("ajslice.gui.view3d", fromlist=["x"]
                                                                        ).CAMERA_PRESETS[c]
    bv.orbit(15, 5)
    bv._auto_fit = False                                         # as a mouse orbit does
    el, az = bv.opts["elevation"], bv.opts["azimuth"]
    ws.set_layer(k + 1)
    assert (bv.opts["elevation"], bv.opts["azimuth"]) == (el, az)
    # the same plan re-shown (keep_layer): the user's camera stays too
    ws.show_plan(synth["plan"], synth["statuses"], ranges=synth["ranges"], mesh=synth["mesh"],
                 explain=synth["explain"], keep_layer=True)
    QtWidgets.QApplication.processEvents()
    assert ws.layer() == k + 1 and (bv.opts["elevation"], bv.opts["azimuth"]) == (el, az)
    # ghost and Z display scale
    ws.ghost_btn.setChecked(False)
    assert not bv.ghost.visible()
    ws.set_zscale(5)
    assert bv.zscale == 5 and "Z × 5 (display only)" in bv.caption.text()
    ws.set_zscale(1)
    # the model view: extents in µm × scale
    ws.set_mode("model")
    QtWidgets.QApplication.processEvents()
    md = ws.md
    assert md is not None and md.n_faces_full > 0
    assert any(lab[1].endswith("µm") for lab in mv.labels)
    assert "µm (x × y × z)" in mv.caption.text()
    ws.set_theme("light")
    assert QtGui.QImage.fromData(ws.grab_png("model"), "PNG").width() > 0
    ws.close()


def test_gl_call_raising_switches_to_fallback(qapp, gl_ok, synth, monkeypatch, caplog):
    """(b) A context exists but a GL call raises: logged, the 3D panes become the fallback, the 2D view works."""
    need_gl(gl_ok)
    from OpenGL import GL
    from OpenGL import error as glerror
    from ajslice.gui import view3d as V3
    ws = make_ws(size=(1200, 800))
    load(ws, synth)
    QtWidgets.QApplication.processEvents()

    def boom(*a, **k):
        raise glerror.GLError(err=1282, result=None, baseOperation=GL.glDrawArrays)

    monkeypatch.setattr(GL, "glDrawArrays", boom)
    with caplog.at_level(logging.ERROR, logger="ajslice.gui.view3d"):
        ws.build_view.update()
        ws.build_view.grab()                                        # forces a paint
        for _ in range(5):
            QtWidgets.QApplication.processEvents()
    monkeypatch.undo()
    assert isinstance(ws.build_view, V3.GLFallback) and isinstance(ws.model_view, V3.GLFallback)
    assert not ws.gl.ok and "failed" in ws.gl.reason
    assert any("3D view" in r.getMessage() for r in caplog.records)
    ws.set_mode("layer")
    k = first_fail(synth)
    ws.set_layer(k)
    assert ws.layer_view.k == k and ws.layer_view._marks
    ws.close()


def test_gl_initialize_raising_switches_to_fallback(qapp, gl_ok, synth, monkeypatch):
    """(b') initializeGL raises (e.g. RuntimeError from pyqtgraph on an old context)."""
    need_gl(gl_ok)
    from pyqtgraph.opengl import GLViewWidget
    from ajslice.gui import view3d as V3

    def boom(self):
        raise RuntimeError("pyqtgraph.opengl: Requires >= OpenGL 2.1; Found 1.1 (simulated)")

    monkeypatch.setattr(GLViewWidget, "initializeGL", boom)
    from ajslice.gui.workspace import Workspace
    ws = Workspace(persist=False)
    ws.resize(1000, 700)
    ws.show()
    load(ws, synth)
    ws.build_view.grab()
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    monkeypatch.undo()
    assert isinstance(ws.build_view, V3.GLFallback)
    assert "initializeGL" in ws.gl.reason
    assert ws.mode() == "split" and ws.layer_view.isVisible()
    ws.close()


def test_toolbar_controls_do_what_they_say(qapp, gl_ok, plans, tmp_path, monkeypatch):
    """Every toolbar control is real: legend, fit, PNG save dialog, Z menu, camera presets."""
    ws = make_ws(gl=None if gl_ok.ok else False)
    load(ws, plans["coupon"])
    # legend toggle hides / shows every pane's legend
    ws.legend_btn.setChecked(False)
    assert not ws.layer_view.legend.isVisible()
    ws.legend_btn.setChecked(True)
    assert ws.layer_view.legend.isVisible()
    # fit restores the whole-plan frame after a zoom
    ws.set_mode("layer")
    ws.layer_view.vb.scaleBy((0.25, 0.25))
    ws.fit_btn.click()
    (x0, x1), _ = ws.layer_view.vb.viewRange()
    assert x1 - x0 >= (ws.pd.bounds_um[1] - ws.pd.bounds_um[0]) * 0.99
    # Save view as PNG…: writes only the path the dialog returns
    target = tmp_path / "shot.png"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    assert ws.save_png_dialog() == str(target) and target.read_bytes()[:4] == b"\x89PNG"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    assert ws.save_png_dialog() is None                          # cancelled: nothing written
    # the Z menu sets the display scale; camera presets turn the 3D view
    ws.z_actions[10].trigger()
    assert ws._zscale == 10 and ws.z_btn.text() == "Z ×10"
    ws.z_actions[1].trigger()
    if ws.gl.ok:
        ws.set_mode("build")
        ws.cam_btns["top"].click()
        assert ws.build_view.opts["elevation"] == 90.0
        assert ws.groups["camera"].isVisible() and ws.groups["buildup"].isVisible()
    ws.set_mode("layer")
    assert not ws.groups["camera"].isVisible() and ws.groups["layer2d"].isVisible()
    ws.close()


def test_settings_persist_view_options(qapp, tmp_path, monkeypatch):
    """Per-user view options go to QSettings (PanatLab / ajslice, group workspace) — here an ini in tmp_path."""
    from ajslice.gui import workspace as W
    path = str(tmp_path / "ajslice.ini")
    monkeypatch.setattr(W, "_settings", lambda: QtCore.QSettings(path, QtCore.QSettings.Format.IniFormat))
    ws = W.Workspace(persist=True)
    ws.set_option("order", True)
    ws.set_zscale(5)
    ws.close()
    ws2 = W.Workspace(persist=True)
    assert ws2.opt_btns["order"].isChecked() and ws2._zscale == 5
    assert not ws2.opt_btns["ruler"].isChecked()                 # the ruler is a momentary tool
    ws2.close()



# --------------------------------------------------------------------------- #
# fix round (blind QA 2026-10-30): #1 #2 #11 #14 #17 #22 #26
# --------------------------------------------------------------------------- #
def _plot_px(lv) -> str:
    img = lv.grab().toImage()
    r = lv.plot_rect()
    return img.pixelColor(r.left() + r.width() // 2 + 37, r.top() + r.height() // 3 + 11).name()


def test_theme_switch_retints_the_2d_view_without_a_resize(qapp, plans):
    """QA #1: pyqtgraph caches the view background — set_theme must drop it (no resize, no layer move)."""
    light = make_ws(gl=False, size=(900, 700))
    light.set_theme("light")
    load(light, plans["coupon"])
    light.set_mode("layer")
    dark = make_ws(gl=False, size=(900, 700))
    load(dark, plans["coupon"])
    dark.set_mode("layer")
    QtWidgets.QApplication.processEvents()
    want, before = _plot_px(light.layer_view), _plot_px(dark.layer_view)
    assert want != before
    dark.set_theme("light")
    QtWidgets.QApplication.processEvents()
    assert _plot_px(dark.layer_view) == want
    for w in (light, dark):
        w.close()


@pytest.mark.parametrize("gl", [False, None])
def test_zero_layer_plan_is_an_empty_state_in_every_view(qapp, gl_ok, gl):
    """QA #2: a plan with no layers (a zero-height mesh, statuses empty) — every mode, no exception."""
    if gl is None:
        need_gl(gl_ok)
    from ajslice.gui.view_demo import REPO, model_for, profile_300
    from ajslice.pipeline import slice_stl
    flat = REPO / "fixtures" / "synthetic" / "SYNTH_flat_square_1mm.stl"
    res = slice_stl(flat, profile_300(), workers=1)
    assert res.plan.n_layers == 0
    ws = make_ws(gl=gl, size=(1200, 760))
    m = model_for(flat, 40.0, res)
    ws.show_model(m["mesh"], face_mask=m["face_mask"], scale=m["scale"], name=m["name"])
    layers = []
    ws.layerChanged.connect(layers.append)
    ws.show_plan(res.plan, [], ranges=[], mesh=res.mesh, explain=lambda k: None)
    for mode in ("split", "layer", "build", "model", "split"):
        ws.set_mode(mode)
        QtWidgets.QApplication.processEvents()
        assert QtGui.QImage.fromData(ws.grab_png(), "PNG").width() > 0
    ws.set_layer(5)
    ws.step(1)
    ws.next_failure()
    ws.toggle_play()
    assert ws.layer() == 0 and not ws.nav.playing
    assert not ws.nav.slider.isEnabled() and not ws.nav.play_btn.isEnabled()
    assert "nothing to print" in ws.nav.readout.text().lower()
    assert ws.layer_view.message.isVisibleTo(ws.layer_view) and "Nothing to print" in ws.layer_view.message.text()
    if ws.gl.ok:
        assert "Nothing to print" in ws.build_view.caption.text()
    ws.close()


def test_persist_false_neither_reads_nor_writes_qsettings(qapp, tmp_path, monkeypatch):
    """QA #11: persist=False = the defaults, whatever QSettings holds, and nothing written."""
    from ajslice.gui import workspace as W
    path = tmp_path / "user.ini"
    monkeypatch.setattr(W, "_settings", lambda: QtCore.QSettings(str(path), QtCore.QSettings.Format.IniFormat))
    s = W._settings()
    s.setValue("workspace/zscale", 20)
    s.setValue("workspace/ghost", False)
    s.setValue("workspace/opt_order", True)
    s.sync()
    before = path.read_bytes()
    ws = W.Workspace(persist=False)
    assert ws._zscale == 1 and ws.z_btn.text() == "Z ×1"
    assert ws.ghost_btn.isChecked() and not ws.opt_btns["order"].isChecked()
    ws.set_zscale(5)
    ws.set_option("bead", True)
    ws.legend_btn.setChecked(False)
    ws.close()
    assert path.read_bytes() == before


def test_save_view_emits_view_saved(qapp, plans, tmp_path, monkeypatch):
    """QA #14: viewSaved(path) after the PNG is written; nothing on cancel; a failed write → a notice, no signal."""
    ws = make_ws(gl=False)
    load(ws, plans["coupon"])
    got = []
    ws.viewSaved.connect(got.append)
    target = tmp_path / "view.png"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    ws.png_btn.click()
    assert got == [str(target)] and target.read_bytes()[:4] == b"\x89PNG"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    ws.png_btn.click()
    assert got == [str(target)]
    blocked = tmp_path / "a_folder.png"
    blocked.mkdir()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(blocked), "")))
    assert ws.save_png_dialog() is None
    assert got == [str(target)]
    assert ws._notice.isVisible() and "Could not save" in ws._notice.label.text()
    ws.close()


@pytest.mark.parametrize("size", [(1600, 900), (900, 700), (560, 640), (480, 600)])
def test_toolbars_stay_one_row_and_overflow(qapp, gl_ok, synth, size):
    """QA #17: one row at every size; what does not fit goes to the ⋯ menu, which mirrors the tools."""
    ws = make_ws(gl=None if gl_ok.ok else False, size=size)
    load(ws, synth)
    for mode in ("split", "layer", "build", "model"):
        ws.set_mode(mode)
        QtWidgets.QApplication.processEvents()
        for tb in (ws.toolbar, ws.toolbar3d):
            if not tb.isVisible():
                continue
            row = max(g.sizeHint().height() for g in tb.groups) + 2 * tb.pad
            assert tb.height() <= row + 2, f"{mode} {size}: the toolbar wraps"
            pane = ws.stage.width() if mode != "split" else ws.stage.width() // 2
            assert tb.geometry().right() <= (pane if tb is ws.toolbar else ws.stage.width()) + 1
            assert bool(tb.overflow) == tb.more.isVisible()
    ws.set_mode("split")
    QtWidgets.QApplication.processEvents()
    tb = ws.toolbar
    if tb.overflow:
        tb._fill_menu()
        names = [a.text() for a in tb.menu.actions() if not a.isSeparator()]
        assert names, "the ⋯ menu lists the hidden tools"
        if ws.groups["layer2d"] in tb.overflow:
            act = next(a for a in tb.menu.actions() if a.text().startswith("Show print order"))
            was = ws.opt_btns["order"].isChecked()
            act.trigger()
            assert ws.opt_btns["order"].isChecked() is (not was)
    ws.close()


def test_narrow_panes_collapse_legends_and_captions(qapp, synth):
    """QA #17: in a narrow pane the legend starts as a pill and the caption shows one elided line (full text in the
    tooltip); a click expands either; in a wide pane an expanded legend stays under ~20 % of the plot."""
    from ajslice.gui.view3d import NARROW_PANE_PX
    ws = make_ws(gl=False, size=(900, 700))
    load(ws, synth)
    ws.set_mode("split")
    ws.set_layer(first_fail(synth))
    QtWidgets.QApplication.processEvents()
    lv = ws.layer_view
    assert lv.width() < NARROW_PANE_PX
    assert lv.legend.collapsed and lv.legend.height() <= 24
    assert lv.caption.compact and len(lv.caption.shown_lines()) == 1
    assert lv.caption.width() <= lv.plot_rect().width()
    assert all(t in lv.caption.toolTip() for t in lv.caption.plain_lines())
    QTest.mouseClick(lv.legend, Qt.MouseButton.LeftButton)
    assert not lv.legend.collapsed and lv.legend.user_set
    if len(lv.caption.lines) > 1:
        QTest.mouseClick(lv.caption, Qt.MouseButton.LeftButton)
        assert len(lv.caption.shown_lines()) == len(lv.caption.lines)
    ws.resize(1900, 1000)
    ws.set_mode("layer")
    QtWidgets.QApplication.processEvents()
    lv.legend.user_set = False
    lv.layout_hud()
    r = lv.plot_rect()
    if not lv.legend.collapsed:
        assert lv.legend.width() * lv.legend.height() <= 0.2 * r.width() * r.height() + 1
    # v1.0 (B1): captions show one line by default (maintainer: critical information only) — the full caption of a wide
    # pane is the Engineering detail setting now; with it on, a wide pane is not compact (the v0.8 behaviour)
    ws.set_detail(True)
    try:
        lv.layout_hud()
        assert not lv.caption.compact
    finally:
        ws.set_detail(False)
    ws.close()


def test_3d_labels_never_overlap_or_clip(qapp, gl_ok, synth):
    """QA #26: at Z ×20 in a small pane the k marker and the dimension values keep apart and inside the pane."""
    need_gl(gl_ok)
    ws = make_ws(size=(700, 620))
    load(ws, synth)
    ws.set_mode("build")
    ws.set_zscale(20)
    for k in (0, ws.pd.n // 2, ws.pd.n - 1):
        ws.set_layer(k)
        bv = ws.build_view
        img = QtGui.QImage(bv.size(), QtGui.QImage.Format.Format_ARGB32)
        p = QtGui.QPainter(img)
        bv.paint_overlay(p)
        p.end()
        rects = [r for _, r in bv.placed_labels]
        W, H = bv.width(), bv.height()
        assert all(r.left() >= 0 and r.top() >= 0 and r.right() <= W and r.bottom() <= H for r in rects)
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                assert not rects[i].intersects(rects[j]), (bv.placed_labels[i][0], bv.placed_labels[j][0])
    ws.close()


def test_busy_card_and_legends_keep_apart(qapp, synth):
    """QA #26: the busy card never covers a legend."""
    ws = make_ws(gl=False, size=(1500, 900))
    load(ws, synth)
    for mode in ("split", "layer"):
        ws.set_mode(mode)
        ws.set_busy("Slicing SYNTH_cyl_tilt30_d60_h400.stl — layer 120 of 200 (60 %)")
        QtWidgets.QApplication.processEvents()
        card = ws.busy.card.geometry().translated(ws.busy.pos())
        for v in (ws.layer_view, ws.build_view, ws.model_view):
            leg = getattr(v, "legend", None)
            if leg is not None and leg.isVisible():
                lg = QtCore.QRect(v.mapTo(ws.stage, leg.pos()), leg.size())
                assert not lg.intersects(card), mode
        ws.set_busy(None)
    ws.close()


def test_empty_state_text_wraps(qapp):
    """QA #22: the description wraps inside a narrow viewport (no clipped ends)."""
    ws = make_ws(gl=False, size=(520, 600))
    ws.show_empty()
    QtWidgets.QApplication.processEvents()
    e = ws.empty
    for lab in (e.foot, e.text):
        assert lab.wordWrap()
        g = QtCore.QRect(lab.mapTo(e, QtCore.QPoint(0, 0)), lab.size())
        assert g.left() >= 0 and g.right() <= e.width()
        assert lab.sizeHint().width() <= e.box.width() or lab.height() > lab.fontMetrics().height()
    ws.close()



# --------------------------------------------------------------------------- #
# round 2 (blind QA re-check): #30 #31
# --------------------------------------------------------------------------- #
def test_model_mode_survives_other_plans(qapp, synth, plans):
    """#30: once shown, the model stays available until show_empty — show_plan / clear_plan of other plans keep it."""
    from ajslice.gui.view_demo import load_into
    ws = make_ws(gl=False)
    load_into(ws, synth)                                           # show_model, then the STL plan
    assert ws.mode_btns["model"].isEnabled()
    d = plans["pad"]
    ws.show_plan(d["plan"], d["statuses"], ranges=d["ranges"], explain=d["explain"])
    assert ws.mode_btns["model"].isEnabled()
    ws.clear_plan()
    assert ws.mode() == "model" and ws.mode_btns["model"].isEnabled()
    ws.show_plan(synth["plan"], synth["statuses"], ranges=synth["ranges"], mesh=synth["mesh"],
                 explain=synth["explain"], keep_layer=True)
    ws.set_mode("model")
    assert ws.mode() == "model"
    ws.show_empty()
    assert not ws.mode_btns["model"].isEnabled() and ws.empty.isVisible()
    ws.close()


def test_show_empty_kinds(qapp):
    """#31: 'param' leads with Generate (parametricRequested), 'or open a model…' second, no drop-target text."""
    ws = make_ws(gl=False, size=(900, 640))
    got = []
    ws.openRequested.connect(lambda: got.append("open"))
    ws.parametricRequested.connect(lambda: got.append("gen"))
    ws.show_empty("param")
    e = ws.empty
    assert e.gen_btn.property("role") == "primary" and e.open_btn.property("role") == "ghost"
    assert "drop" not in (e.title.text() + e.text.text() + e.foot.text()).lower()
    assert e._row.indexOf(e.gen_btn) < e._row.indexOf(e.open_btn)
    e.gen_btn.click()
    e.open_btn.click()
    QTest.mouseDClick(e, Qt.MouseButton.LeftButton)
    assert got == ["gen", "open", "gen"]
    ws.show_empty()                                                 # no argument = "stl", as before
    assert e.kind == "stl" and e.open_btn.property("role") == "primary" and "drop" in e.text.text()
    assert e._row.indexOf(e.open_btn) < e._row.indexOf(e.gen_btn)
    with pytest.raises(ValueError):
        ws.show_empty("library")
    ws.close()
