"""
v1.0 (builder B1): the layer "print" playback and the coverage overlay (docs/PLAN_v1.0.md §3 B).

Mike 2026-10-31: "keep the speed a uniform constant, its not a physics simulation."

* constant speed — the marker moves the SAME distance every tick (one on-screen speed × the multiplier);
* the order is `preview.coverage.deposition_sequence(plan, k)`; drops as discs, travel dashed;
* the coverage chip / overlay from `layer_coverage` (a monkeypatched fake while builder B2's module is not merged);
* with the real module still raising NotImplementedError, the mode says "coverage not available in this build" and
  stays usable (the .lsp order, approximate widths).
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402
from shapely.geometry import Polygon, box  # noqa: E402

from ajslice.generators import pad_2d, pillar_grid  # noqa: E402
from ajslice.gui import playback as PB  # noqa: E402
from ajslice.preview import coverage as COV  # noqa: E402
from ajslice.rules.constraints import run_all_checks  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def fake_strokes(plan, k, *, include_travel=True):
    """A known layer: a 1,000 µm line, travel, a drop, travel, a 1,000 µm line back."""
    S = COV.Stroke
    return [S(0, "path", "L1", np.array([[0.0, 0.0], [1.0, 0.0]]), 0.056, 1.0),
            S(1, "travel", "", np.array([[1.0, 0.0], [1.0, 0.2]]), 0.0, 0.2),
            S(2, "drop", "C1", np.array([[1.0, 0.2]]), 0.030, 0.0),
            S(3, "travel", "", np.array([[1.0, 0.2], [1.0, 0.4]]), 0.0, 0.2),
            S(4, "path", "L2", np.array([[1.0, 0.4], [0.0, 0.4]]), 0.056, 1.0)]


def fake_coverage(plan, k, *, design=None):
    gap = box(0.4, 0.1, 0.441, 0.3)
    return COV.LayerCoverage(k=k, design=box(0, 0, 1, 0.4), deposited=box(0, 0, 1, 0.4).difference(gap), gaps=gap,
                             spill=box(1.0, 0.0, 1.02, 0.05), overlap=Polygon(), coverage=0.96, largest_gap_um=41.0,
                             gap_area_um2=8200.0)


@pytest.fixture
def no_cov(monkeypatch):
    """A build without builder B2's model: the frozen functions raise NotImplementedError (as in Phase 0)."""
    def nie(*a, **k):
        raise NotImplementedError("builder B2 implements preview.coverage")
    monkeypatch.setattr(COV, "deposition_sequence", nie)
    monkeypatch.setattr(COV, "layer_coverage", nie)
    return monkeypatch


@pytest.fixture
def fake_cov(monkeypatch):
    monkeypatch.setattr(COV, "deposition_sequence", fake_strokes)
    monkeypatch.setattr(COV, "layer_coverage", fake_coverage)
    return monkeypatch


def make_ws(plan, size=(1100, 800)):
    from ajslice.gui.workspace import Workspace
    ws = Workspace(gl=False, persist=False)
    ws.resize(*size)
    ws.show()
    st = H.plan_status_for(plan)
    ws.show_plan(plan, st["statuses"], ranges=st["ranges"])
    ws.set_mode("layer")
    QApplication.processEvents()
    return ws


@pytest.fixture
def pad_plan():
    prof = H.build_profile(300, {})
    p = pad_2d(1.0, 1, prof, pitch_mm=0.1, name="PadT")
    run_all_checks(p)
    return p


# --------------------------------------------------------------------------- #
# the timeline (Qt-free)
# --------------------------------------------------------------------------- #
def test_timeline_follows_the_sequence_and_moves_at_one_speed(fake_cov, pad_plan):
    strokes, src, err = PB.sequence(pad_plan, 0)
    assert src == PB.SOURCE_COVERAGE and err is None
    assert [(s.kind, s.feature_id) for s in strokes] == [(s.kind, s.feature_id) for s in fake_strokes(pad_plan, 0)]
    tl = PB.Timeline(strokes)
    assert tl.total == pytest.approx(2400.0)                     # 1,000 + 200 + 0 + 200 + 1,000 µm
    assert tl.n_features == 3 and tl.feature_ends == pytest.approx([1000.0, 1200.0, 2400.0])
    ds = PB.step_um(2.0, 4.0)                                    # 2 µm per px, ×4
    assert ds == pytest.approx(PB.PRINT_PX_PER_S * 4 * PB.TICK_MS / 1000.0 * 2.0)
    marks = [tl.marker(i * ds) for i in range(int(1000 // ds))]
    gaps = [math.dist(a, b) for a, b in zip(marks, marks[1:])]
    assert max(gaps) - min(gaps) < 1e-9                         # equal marker distance per tick on the line
    assert tl.done_count(1200.0) == 3                            # the drop is done when the marker reaches it
    assert tl.features_done(1199.0) == 1 and tl.features_done(1200.0) == 2
    assert tl.next_feature_end(0.0) == pytest.approx(1000.0) and tl.next_feature_end(1000.0) == pytest.approx(1200.0)
    i, part = tl.partial(500.0)
    assert i == 0 and part[-1] == pytest.approx([500.0, 0.0])


def test_without_the_coverage_model_the_lsp_order_plays(no_cov, pad_plan):
    strokes, src, err = PB.sequence(pad_plan, 0)                 # deposition_sequence raises NotImplementedError
    assert src == PB.SOURCE_FALLBACK
    paths = [s for s in strokes if s.kind == "path"]
    assert len(paths) == len(pad_plan.paths) and all(s.width_um == pytest.approx(55.0) for s in paths)
    cv = PB.coverage(pad_plan, 0)
    assert not cv.available and cv.chip() == "coverage not available in this build"


def test_pillar_drops_are_discs_in_print_order():
    prof = H.build_profile(300, {})
    g = pillar_grid(prof, 5, 0.5, 2, col_angles_deg=[90, 60], name="G")
    strokes, src, _ = PB.sequence(g, 2)
    drops = [s for s in strokes if s.kind == "drop"]
    assert drops and all(s.length_um == 0 and s.width_um > 0 for s in drops)
    if src == PB.SOURCE_FALLBACK:
        from ajslice.gui.viewdata import PlanData
        o = PlanData(g, ()).order(2)
        assert len(drops) == sum(1 for e in o["entities"] if e.kind == "arc")


# --------------------------------------------------------------------------- #
# the workspace
# --------------------------------------------------------------------------- #
def test_print_mode_constant_speed_per_tick(qapp, fake_cov, pad_plan):
    ws = make_ws(pad_plan)
    try:
        assert ws.print_btn.isEnabled()
        ws.set_print_mode(True)
        assert ws.print_mode() and ws.printbar.isVisible() and ws.layer_view.print_on
        st = ws.print_state()
        assert st["order"] == [(s.kind, s.feature_id) for s in fake_strokes(pad_plan, 0)]
        assert st["source"] == PB.SOURCE_COVERAGE
        ws.set_print_speed(4)
        ws.tick_log.clear()
        ws._pplaying = True
        for _ in range(12):
            ws._print_tick()
        s = [t[0] for t in ws.tick_log]
        d = np.diff([0.0] + s)
        assert np.ptp(d[:-1]) < 1e-9 and d[0] > 0                 # the same Δs every tick (not a physics model)
        assert d[0] == pytest.approx(PB.step_um(ws.um_per_px(), 4.0))
        on_line = [m for (si, m) in ws.tick_log if si <= 1000.0]
        dist = [math.dist(a, b) for a, b in zip(on_line, on_line[1:])]
        assert len(dist) >= 2 and max(dist) - min(dist) < 1e-6     # equal marker distance on screen
        # play to the end: the layer is complete and the playback stops
        for _ in range(10000):
            if not ws._pplaying:
                break
            ws._print_tick()
        assert not ws._pplaying and ws.print_state()["s_um"] == pytest.approx(2400.0)
        assert ws.print_state()["features_done"] == 3
    finally:
        ws.close()


def test_print_controls_step_scrub_and_layers_below(qapp, fake_cov, pad_plan):
    ws = make_ws(pad_plan)
    try:
        ws.set_print_mode(True)
        ws.print_step()
        assert ws.print_state()["s_um"] == pytest.approx(1000.0) and ws.print_state()["features_done"] == 1
        ws.print_step()
        assert ws.print_state()["features_done"] == 2
        ws.print_seek(0.5)
        assert ws.print_state()["s_um"] == pytest.approx(1200.0)
        assert ws.printbar.slider.value() == 500
        lv = ws.layer_view
        assert lv._pmarks and lv._pmarks[0]["kind"] == "nozzle"
        assert any(k.startswith("bead:") for k in lv._pitems)      # beads at their width behind the marker
        assert lv._pitems["travel"].pen().style() != 1              # travel dashed (a custom dash pattern)
        ws.set_print_below(True)
        assert ws.print_state()["below"]
        ws.print_play()
        assert ws._pplaying and ws.printbar.play._icon_name == "pause"
        ws.print_play()
        assert not ws._pplaying
        ws.set_print_mode(False)
        assert not ws.printbar.isVisible() and not lv.print_on and not lv._pitems
    finally:
        ws.close()


def test_coverage_chip_and_overlay(qapp, fake_cov, pad_plan):
    ws = make_ws(pad_plan)
    try:
        ws.set_print_mode(True)
        ws.coverage_now()
        lv = ws.layer_view
        assert lv.covchip.isVisible()
        assert lv.covchip.text() == "Coverage 96.0% · largest gap 41 µm"
        assert lv.covchip.property("status") == "warn"
        assert "gaps" in lv._pitems and "spill" in lv._pitems        # gaps red, spill amber
        assert ws.print_state()["coverage"]["largest_gap_um"] == pytest.approx(41.0)
        ws.set_print_coverage(False)
        assert "gaps" not in lv._pitems and lv.covchip.isVisible()  # the chip stays, the overlay goes
    finally:
        ws.close()


def test_coverage_not_available_stays_usable(qapp, no_cov, pad_plan):
    ws = make_ws(pad_plan)
    try:
        ws.set_print_mode(True)
        ws.coverage_now()
        assert ws.layer_view.covchip.text() == "coverage not available in this build"
        ws.set_print_speed(64)
        ws._pplaying = True
        for _ in range(5):
            ws._print_tick()
        st = ws.print_state()
        assert st["s_um"] > 0 and st["source"] == PB.SOURCE_FALLBACK
        assert "approximate bead widths" in ws.layer_view.caption.text()
    finally:
        ws.close()


def test_print_follows_the_layer_and_space_plays_it(qapp, fake_cov):
    prof = H.build_profile(300, {})
    g = pillar_grid(prof, 6, 0.5, 2, col_angles_deg=[90, 70], name="G")
    run_all_checks(g)
    ws = make_ws(g)
    try:
        ws.set_print_mode(True)
        ws.print_seek(1.0)
        ws.set_layer(3)
        QApplication.processEvents()
        assert ws.print_state()["k"] == 3 and ws.print_state()["s_um"] == 0.0     # a new layer starts at the start
        ws._space()
        assert ws._pplaying
        ws._space()
        assert not ws._pplaying
    finally:
        ws.close()


def test_print_toggle_waits_for_a_plan(qapp):
    from ajslice.gui.workspace import Workspace
    ws = Workspace(gl=False, persist=False)
    try:
        ws.set_print_mode(True)
        assert not ws.print_mode()
    finally:
        ws.close()


def test_buildup_shows_layer_k_as_printed(qapp, fake_cov, pad_plan):
    from ajslice.gui import view3d as V3
    if not V3.gl_status().ok:
        pytest.skip("needs OpenGL (run under Xvfb)")
    from ajslice.gui.workspace import Workspace
    ws = Workspace(persist=False)
    ws.resize(1200, 800)
    ws.show()
    try:
        st = H.plan_status_for(pad_plan)
        ws.show_plan(pad_plan, st["statuses"], ranges=st["ranges"])
        ws.set_mode("split")
        ws.set_print_mode(True)
        ws.print_seek(0.25)
        QApplication.processEvents()
        bv = ws.build_view
        assert bv._partial is not None and len(bv._partial) > 0 and bv._nozzle is not None
        n_partial = len(bv._partial)
        ws.print_seek(1.0)
        assert len(bv._partial) > n_partial
        ws.set_print_mode(False)
        assert bv._partial is None
    finally:
        ws.close()


# --------------------------------------------------------------------------- #
# with module's coverage model (merged 2026-10-31)
# --------------------------------------------------------------------------- #
def _real_model() -> bool:
    try:
        COV.deposition_sequence(pad_2d(0.5, 1, H.build_profile(300, {}), pitch="auto", name="X"), 0)
        return True
    except (NotImplementedError, TypeError):
        return False


def test_real_model_group_pad_shows_the_gaps_dense_pad_none(qapp):
    if not _real_model():
        pytest.skip("builder B2's coverage model is not in this build")
    prof = H.build_profile(300, {})
    for pitch, gaps in (("group", True), ("auto", False)):
        plan = pad_2d(1.0, 1, prof, pitch=pitch, name="PadR")
        run_all_checks(plan)
        ws = make_ws(plan)
        try:
            ws.set_print_mode(True)
            st = ws.print_state()
            assert st["source"] == PB.SOURCE_COVERAGE
            assert st["order"] == [(s.kind, s.feature_id) for s in COV.deposition_sequence(plan, 0)]
            cv = ws.coverage_now()
            lc = COV.layer_coverage(plan, 0)
            assert cv.available and cv.coverage == pytest.approx(lc.coverage)
            chip = ws.layer_view.covchip.text()
            if gaps:                                   # 100 µm per turn vs a 55 µm bead: the open bands (user/process SEM)
                assert "largest gap" in chip and cv.gaps and ws.layer_view.covchip.property("status") == "warn"
                assert 35.0 < cv.largest_gap_um < 55.0
            else:                                      # maintainer: "a fully 2D Dense circle"
                assert chip.endswith("no gaps") and cv.coverage == pytest.approx(1.0)
        finally:
            ws.close()


def test_real_model_coverage_is_fetched_off_the_ui_thread(qapp):
    if not _real_model():
        pytest.skip("builder B2's coverage model is not in this build")
    import time as _t
    prof = H.build_profile(300, {})
    plan = pad_2d(1.0, 1, prof, pitch="group", name="PadR")
    run_all_checks(plan)
    ws = make_ws(plan)
    try:
        ws.set_print_mode(True)
        assert "computing" in ws.layer_view.covchip.text()
        t0 = _t.monotonic()
        while _t.monotonic() - t0 < 20 and "computing" in ws.layer_view.covchip.text():
            QApplication.processEvents()
            _t.sleep(0.02)
        assert ws.layer_view.covchip.text().startswith("Coverage ")
        assert ws.print_state()["coverage"]["available"]
    finally:
        ws.close()
