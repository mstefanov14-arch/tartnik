"""1.8.1: the background checks that lost their cancel in 1.7.2 get it back, and the general promise of a cancel.

1.7.2 replaced the thread-exception cancel by a co-operative token (`gui/tasks.py`): a job stops only where its work
checks the token. Two work functions took no token, so a stopped or superseded job ran to its end:
`gui.inspector.sensitivity_results` (the "if the layer or angle is off" re-slices) and `gui.stl_panel.orient_check`
(the "way up" check). Both take `cancel_token=None` now, checked between sensitivity cases / between ways up.

Each test counts the work a superseded run did (the slices it made), never its seconds. Synthetic fixtures only, at
preset 300 (40°, 2 µm, 30 µm, as the command line gives them) and at preset 300-LFP.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from ajslice.model import ProcessProfile

REPO = Path(__file__).resolve().parents[2]
TILT30 = REPO / "fixtures" / "synthetic" / "SYNTH_cyl_tilt30_d60_h400.stl"
PRESETS = ("300", "300-LFP")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, critical_angle_deg=40.0, layer_height_um=2.0, arc_diameter_um=30.0)
    return ProcessProfile.from_nozzle(name)


def _mesh():
    from ajslice.io.stl import load_mesh
    return load_mesh(TILT30)


def _wait(cond, bg, timeout_s=30.0):
    import time
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout_s:
        QApplication.processEvents()
        bg._poll()
        time.sleep(0.005)
    return cond()


class _Gate:
    """A stand-in slice that counts its calls; the first call waits until the test lets it go."""

    def __init__(self, result):
        self.calls = 0
        self.entered = threading.Event()
        self.go = threading.Event()
        self._result = result

    def __call__(self, *a, **k):
        self.calls += 1
        if self.calls == 1:
            self.entered.set()
            assert self.go.wait(30), "the test never released the first slice"
        return self._result(*a, **k)


# --------------------------------------------------------------------------------------------- sensitivity
class _Res:
    class plan:                                       # noqa: N801 — the shape `sensitivity_results` reads
        n_layers = 7

    @staticmethod
    def layer_status_counts():
        return {"fail": 3}


@pytest.mark.parametrize("preset", PRESETS)
def test_superseded_sensitivity_run_stops_before_its_next_case(qapp, monkeypatch, preset):
    """Two cases at full length; a run superseded during its first case slices no second one."""
    import ajslice.pipeline as PL
    from ajslice.gui import inspector as I
    from ajslice.gui.tasks import Background
    prof = _prof(preset)
    assert len(I.sensitivity_cases(prof)) == 2
    full = _Gate(lambda *a, **k: _Res())
    full.go.set()
    monkeypatch.setattr(PL, "slice_mesh_obj", full)
    assert I.sensitivity_results(_Mesh(), prof, as_set=3) == [(3, 7), (3, None), (3, 7)] and full.calls == 2
    gate = _Gate(lambda *a, **k: _Res())
    monkeypatch.setattr(PL, "slice_mesh_obj", gate)
    bg = Background(max_workers=1)
    done, failed = [], []
    try:
        bg.submit_job("sensitivity", I.sensitivity_results, _Mesh(), prof, as_set=3, on_done=done.append,
                      on_error=failed.append)
        old = bg.job("sensitivity")
        assert gate.entered.wait(30)
        bg.submit_job("sensitivity", lambda: "newer", on_done=done.append)      # supersedes the running one
        gate.go.set()
        assert old.join(30)
        assert gate.calls == 1, gate.calls                                     # the second case never started
        assert _wait(lambda: done == ["newer"], bg) and not failed
        from ajslice.gui.tasks import JobCancelled
        assert isinstance(old.future.exception(), JobCancelled)
    finally:
        bg.shutdown()


class _Mesh:
    def copy(self):
        return self


@pytest.mark.parametrize("preset", PRESETS)
def test_sensitivity_results_are_the_same_with_and_without_a_token(preset):
    """The real re-slices of a synthetic model: an unset token changes nothing."""
    from ajslice.gui import inspector as I
    from ajslice.gui.tasks import CancelToken
    prof = _prof(preset)
    m = _mesh()
    a = I.sensitivity_results(m, prof, as_set=5, as_set_layers=200)
    b = I.sensitivity_results(m, prof, as_set=5, as_set_layers=200, cancel_token=CancelToken())
    assert a == b and len(a) == 3


# --------------------------------------------------------------------------------------------- the way up
@pytest.mark.parametrize("preset", PRESETS)
def test_superseded_orient_check_stops_before_its_next_slice(qapp, monkeypatch, preset):
    """The way-up check slices as loaded, then up to `N_CONFIRM` better-scoring ways up. A run superseded during its
    first slice makes no second one; the same run not superseded makes them all."""
    from ajslice import orient as O
    from ajslice.gui import stl_panel as S
    from ajslice.gui.tasks import Background, JobCancelled
    prof = _prof(preset)
    m = _mesh()

    # a stand-in confirming slice: every way up 5 of 10 layers fail, counted
    full = _Gate(lambda *a, **k: None)
    full.go.set()
    monkeypatch.setattr(O, "slice_counts", lambda *a, **k: (lambda pose: (full(), O.Checked(pose, 10, 5, 0))[1]))
    ref = S.orient_check(m, prof, 1.0)
    n_full = full.calls
    assert n_full >= 2, (n_full, ref.reason, ref.notes)                        # as loaded + at least one other way
    gate = _Gate(lambda *a, **k: None)
    monkeypatch.setattr(O, "slice_counts", lambda *a, **k: (lambda pose: (gate(), O.Checked(pose, 10, 5, 0))[1]))
    bg = Background(max_workers=1)
    done, failed = [], []
    try:
        bg.submit_job("orient", S.orient_check, m.copy(), prof, 1.0, True, on_done=done.append,
                      on_error=failed.append)
        old = bg.job("orient")
        assert gate.entered.wait(60)
        bg.submit_job("orient", lambda: "newer", on_done=done.append)
        gate.go.set()
        assert old.join(60)
        assert gate.calls == 1 < n_full, (gate.calls, n_full)
        assert _wait(lambda: done == ["newer"], bg) and not failed
        assert isinstance(old.future.exception(), JobCancelled)
    finally:
        bg.shutdown()


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_orient_check_is_the_same_with_and_without_a_token(preset):
    """The real way-up check of a synthetic model (its real confirming slices): an unset token changes nothing."""
    from ajslice.gui import stl_panel as S
    from ajslice.gui.tasks import CancelToken
    prof = _prof(preset)
    m = _mesh()
    a = S.orient_check(m.copy(), prof, 1.0)
    b = S.orient_check(m.copy(), prof, 1.0, cancel_token=CancelToken())

    def facts(s):
        return (s.reason, list(s.notes), [x.key() for x in s.scores], [x.pose.text() for x in s.ranked],
                None if s.as_loaded is None else s.as_loaded.as_dict(), [c.as_dict() for c in s.checked],
                None if s.best is None else s.best.as_dict(),
                None if s.unconfirmed is None else s.unconfirmed.pose.text())
    assert facts(a) == facts(b)


# --------------------------------------------------------------------------------------------- the general promise
def test_a_job_that_ignores_the_token_is_reported_cancelled_at_once_and_its_late_result_is_dropped(qapp):
    """`Background.cancel(slot)` on a job whose work never checks the token: the job is reported cancelled at once
    (its future holds `JobCancelled`, the slot is no longer busy) and the result it returns later is never delivered.

    Such a job still runs to its end on its thread: with a co-operative token nothing can stop work that does not
    look at it. That is the known limit of co-operative cancel (1.7.2); the work functions that matter check it."""
    from ajslice.gui.tasks import Background, JobCancelled
    release = threading.Event()
    ran = []

    def ignores_the_token(n):
        assert release.wait(30)
        ran.append(n)
        return n

    bg = Background(max_workers=1)
    done, failed = [], []
    try:
        bg.submit_job("work", ignores_the_token, 42, on_done=done.append, on_error=failed.append)
        job = bg.job("work")
        assert job is not None and job.running
        assert bg.cancel("work")
        assert isinstance(job.future.exception(timeout=0), JobCancelled)           # reported cancelled at once
        assert not bg.busy("work") and bg.job("work") is None
        assert job._thread.is_alive() and not ran                                  # its work has not finished
        release.set()
        assert job.join(30) and ran == [42]                                        # it ran to its end ...
        assert _wait(lambda: not bg._pending, bg)
        assert isinstance(job.future.exception(timeout=0), JobCancelled)           # ... and its result was dropped
        assert done == [] and failed == []
    finally:
        release.set()
        bg.shutdown()
