"""
*Find a size* says its time before it runs, and the work budget reaches the app (Tartnik 1.9, row B3; follow-up W4).

* `find_size.search_time`: a **worst case** (every run it may make ends at its cap: runs × (`TRY_CAP_S` + the
  worker's `CANCEL_GRACE_S`)) and a **typical** time (each run at its usual time, `try_typical_s`: a start cost + the
  measured number of slices × one slice of the model at that height, read in reference seconds of work from the slice
  on screen's contours); the constants are registered on the Assumptions page.
* The sheet asks once before the search starts, with both times (`time_question`); Cancel starts nothing; any other
  answer runs it — a sheet with no window's question (on its own, as every other test drives it) or a window whose
  dialogs have no question (the tests' stub) runs at once: the existing pattern that keeps the tests non-modal.
* *Same designs on any computer* (off by default) passes ``budget="work"`` to the optimizer's runs and to Find a
  size's runs; off, the parameters are as before.

SYNTHETIC inputs only; offscreen.  Each sheet test runs at preset 300 and at preset 300-LFP.
"""
from __future__ import annotations

import types

import pytest
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize import find_size as FS

PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300lfp")]


def _prof(pid: str):
    return ProcessProfile.from_nozzle(int(pid) if pid.isdigit() else pid)


# --------------------------------------------------------------------------- #
# the time (Qt-free)
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_worst_case_is_every_run_at_its_cap_and_typical_is_below_it():
    from ajslice.optimize.worker import CANCEL_GRACE_S
    s = FS.SizeSearch(380.0, heights=[38.0, 190.0, 380.0, 570.0, 760.0], layer_um=2.0)
    t = FS.search_time(s, contours_per_layer=3.0)
    assert t["runs"] == s.planned() == 7
    assert t["worst_s"] == pytest.approx(7 * (FS.TRY_CAP_S + CANCEL_GRACE_S))
    assert len(t["per_try"]) == 7 and all(0 < sec <= FS.TRY_CAP_S for _h, sec in t["per_try"])
    assert t["typical_s"] == pytest.approx(sum(sec for _h, sec in t["per_try"]))
    assert 0 < t["one_s"] <= t["typical_s"] < t["worst_s"]
    # taller heights take longer; more outlines per layer take longer
    by_h = dict(t["per_try"])
    assert by_h[760.0] > by_h[380.0] > by_h[38.0]
    assert FS.search_time(s, contours_per_layer=6.0)["typical_s"] > t["typical_s"]
    # no count from the slice on screen: the per-layer rate
    t0 = FS.search_time(s, contours_per_layer=None)
    assert t0["one_s"] == pytest.approx(min(FS.TRY_CAP_S, FS.FIND_TRY_START_S + FS.FIND_TRY_S_PER_LAYER * 190))


@pytest.mark.tier0
def test_a_try_never_counts_more_than_its_cap():
    assert FS.try_typical_s(1.0e6, 2.0, 50.0) == FS.TRY_CAP_S
    assert FS.try_typical_s(1.0e6, 2.0, None) == FS.TRY_CAP_S


@pytest.mark.tier0
def test_the_slice_work_is_the_work_meters_own_weights():
    from ajslice.workmeter import WORK_UNITS_PER_S, WORK_WEIGHTS
    w = FS.slice_work_s(100, 2.5)
    assert w == pytest.approx(100 * (WORK_WEIGHTS["layers_sliced"] + 2.5 * WORK_WEIGHTS["contours_classified"])
                              / WORK_UNITS_PER_S)


@pytest.mark.tier0
def test_the_question_says_both_times_and_how():
    s = FS.SizeSearch(300.0, heights=[30.0, 150.0, 300.0, 450.0, 600.0], layer_um=2.0)
    t = FS.search_time(s, contours_per_layer=2.5)
    title, text = FS.time_question(t)
    head = text.split("\n\n")[0]
    assert title == "Find a size"
    assert FS.minutes_text(t["typical_s"]) in head and FS.minutes_text(t["worst_s"]) in head
    assert "Typical" in text and "Worst case" in text and "Stop" in text
    assert "--" not in text and "CLI" not in text                    # no command-line words in the app


@pytest.mark.tier0
def test_minutes_text():
    assert FS.minutes_text(4.2) == "5 s" and FS.minutes_text(42.0) == "50 s"
    assert FS.minutes_text(61.0) == "2 min" and FS.minutes_text(2114.0) == "36 min"
    assert FS.minutes_text(3600.0) == "1 h" and FS.minutes_text(3901.0) == "1 h 6 min"


@pytest.mark.tier0
def test_the_constants_are_registered_with_their_measurement():
    from ajslice.assumptions import find
    for name in ("FIND_TRY_START_S", "FIND_TRY_SLICES", "FIND_TRY_S_PER_LAYER"):
        a = find(name, "ajslice.optimize.find_size")
        assert a is not None, name
        assert "[ASSUMED]" in a.source and "measured" in a.source, a.source
        assert float(a.value()) == pytest.approx(float(getattr(FS, name)))
    assert "MISSING" not in FS.FIND_TIME_MEASURED


# --------------------------------------------------------------------------- #
# the work budget reaches the probe
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_the_probe_passes_the_work_budget_only_when_asked(monkeypatch):
    from ajslice.optimize import candidates as C
    seen = []

    def fake(source, profile, **kw):
        seen.append(dict(kw))
        return C.Candidates([], why="test")
    monkeypatch.setattr(C, "optimize", fake)
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 0.2))
    FS.optimize(mesh, _prof("300"), intent="preserve", target_height_mm=0.2)
    FS.optimize(mesh, _prof("300"), intent="preserve", target_height_mm=0.2, budget="work")
    assert "budget" not in seen[0] and seen[1]["budget"] == "work"


# --------------------------------------------------------------------------- #
# the sheet (on its own, offscreen)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ajslice.gui import style
    app = QApplication.instance() or QApplication([])
    style.apply(app, "dark")
    return app


FLAT = trimesh.creation.box(extents=(20.0, 20.0, 1.0))                # a flat SYNTHETIC part


@pytest.fixture(params=PRESETS)
def sheet(request, qapp):
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.optimizer import OptimizerSheet
    from ajslice.gui.stl_panel import memory_model
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.ui import _helpers as H
    pid = request.param
    prof = _prof(pid)
    host = QWidget()
    host.resize(1600, 1000)
    sh = OptimizerSheet(host, active_profile=lambda: (pid, prof),
                        slice_options=lambda: {"edge": "auto", "order": "nearest", "thin": "widen", "growth": "auto"})
    res = slice_mesh_obj(FLAT.copy(), prof, target_height_mm=0.1)
    stat = H.layer_status_for(res)
    ps = types.SimpleNamespace(plan=res.plan, statuses=stat["statuses"], key=("syn", "flat", pid), result=res,
                               mesh=None)
    sh.set_source(ps, model=memory_model(FLAT.copy(), "flat"), nozzle=pid,
                  size={"mode": "height", "sha": "x", "height_um": 150.0, "width_um": 3000.0})
    sh.open_sheet() if hasattr(sh, "open_sheet") else sh.show()
    from .test_v13_size import pump
    pump(0.05)
    yield sh
    if sh.job is not None and sh.job.running:
        sh.job.cancel()
        from .test_v13_size import wait
        wait(lambda: not sh.running(), 10)
    sh.deleteLater()
    host.deleteLater()


def test_the_sheet_asks_with_both_times_and_cancel_starts_nothing(sheet, monkeypatch):
    from .test_v13_size import install_fake, wait
    calls = install_fake(monkeypatch, lambda h: h >= 100.0)
    asked = []
    sheet._ask = lambda title, text, choices: (asked.append((title, text, [k for k, _ in choices])), "cancel")[1]
    times = sheet.find_time()
    assert times is not None and times["contours_per_layer"] and times["typical_s"] < times["worst_s"]
    sheet.start_find_size()
    assert len(asked) == 1 and asked[0][0] == "Find a size" and asked[0][2] == ["find", "cancel"]
    head = asked[0][1].split("\n\n")[0]
    assert FS.minutes_text(times["typical_s"]) in head and FS.minutes_text(times["worst_s"]) in head
    assert sheet._find is None and sheet.job is None and not calls                 # Cancel: nothing ran
    # the answer "Find a size": the search runs, as before
    sheet._ask = lambda title, text, choices: (asked.append(title), "find")[1]
    sheet.start_find_size()
    assert len(asked) == 2
    assert wait(lambda: sheet._find is not None and not sheet._find["active"], 60)
    assert calls and sheet._find["times"]["runs"] == sheet._find["search"].planned()


def test_without_a_question_the_search_runs_at_once(sheet, monkeypatch):
    """The bypass every other test relies on: no window question (the sheet on its own) → no modal box."""
    from .test_v13_size import install_fake, wait
    calls = install_fake(monkeypatch, lambda h: h >= 100.0)
    assert sheet._ask is None
    sheet.start_find_size()
    assert wait(lambda: sheet._find is not None and not sheet._find["active"], 60)
    assert calls and sheet._find["search"].pick() is not None


def test_the_work_budget_box_reaches_the_runs_and_the_probes(sheet, monkeypatch):
    from ajslice.gui.optimizer import WORK_BUDGET_TEXT, run_params
    from .test_v13_size import install_fake, wait
    box = sheet.work_budget
    assert box.text() == WORK_BUDGET_TEXT and not box.isChecked()
    assert "budget" not in sheet.params() and "budget" not in run_params(sheet.params())      # off: as before
    box.setChecked(True)
    assert sheet.params()["budget"] == "work" and run_params(sheet.params())["budget"] == "work"
    assert "--" not in box.toolTip() and "CLI" not in box.toolTip()
    seen = []
    from ajslice.optimize import worker as Wk
    real = Wk.start

    def spy(source, profile, prm, *a, **k):
        seen.append(dict(prm))
        return real(source, profile, prm, *a, **k)
    monkeypatch.setattr(Wk, "start", spy)
    install_fake(monkeypatch, lambda h: h >= 100.0)
    sheet.start_find_size()
    assert wait(lambda: sheet._find is not None and not sheet._find["active"], 60)
    assert seen and all(p.get("budget") == "work" and p.get("probe") for p in seen)
    box.setChecked(False)
