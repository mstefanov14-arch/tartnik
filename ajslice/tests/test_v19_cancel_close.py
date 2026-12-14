"""1.9: a cancelled job stops, and the app waits for its workers when it closes.

A lattice Generate checked its cancel token while it built the columns and the design and during its self-check, but
not in the electrode metrics nor before the print-time estimate, so a cancelled Generate ran on in its thread; and
nothing waited for that thread when the window closed. A daemon thread still inside the geometry library while the
interpreter shuts down can crash the process on its way out (it did: rc 139 after every test had passed).

Each test counts the work a cancelled run did after its cancel (the calls it made), and bounds its seconds only
generously, for a loaded machine. Lattices are generated here (synthetic); presets 300 (40°, 2 µm, 30 µm, as the
command line gives them) and 300-LFP.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import logging
import threading
import time

import pytest

pytest.importorskip("PySide6")

from ajslice import lattice as L  # noqa: E402
from ajslice.gui import lattice_page as LP  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402

from .test_gui_app import pump, qapp, wait, win  # noqa: E402,F401

PRESETS = ("300", "300-LFP")
#: how long a cancelled job's thread may take to end on a loaded machine (s): generous on purpose — the work it may
#: still do is one layer of one step (ours) [ASSUMED]
CANCEL_BOUND_S = 30.0
#: how long closing the window may wait for a cancelled Generate in these tests (s), set in place of the app's own
#: `tasks.SHUTDOWN_WAIT_S` so a loaded machine cannot make the test flaky (ours) [ASSUMED]
CLOSE_BOUND_S = 60.0
#: a small lattice (seconds to generate) and one that runs for minutes uncancelled (the app's default 10 × 10)
SMALL = dict(nx=2, ny=2, cell_um=200.0)
LONG = dict(nx=10, ny=10)


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, critical_angle_deg=40.0, layer_height_um=2.0, arc_diameter_um=30.0)
    return ProcessProfile.from_nozzle(name)


def _values(**extra) -> dict:
    return dict(LP.family_defaults("pillar_strut"), **extra)


class _Gate:
    """Wraps `fn`: counts its calls (only those made on a thread named `thread`, when given; others pass through);
    the first counted call signals `entered` and waits until the test lets it go."""

    def __init__(self, fn, thread: str | None = None):
        self.fn, self.thread = fn, thread
        self.calls = 0
        self.entered = threading.Event()
        self.go = threading.Event()

    def __call__(self, *a, **k):
        if self.thread is None or threading.current_thread().name == self.thread:
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                assert self.go.wait(120), "the test never released the first call"
        return self.fn(*a, **k)


class _Count:
    """Wraps `fn`: the name of the thread of each call."""

    def __init__(self, fn):
        self.fn, self.threads = fn, []

    @property
    def calls(self) -> int:
        return len(self.threads)

    def __call__(self, *a, **k):
        self.threads.append(threading.current_thread().name)
        return self.fn(*a, **k)


_PLANS: dict = {}


def _small_plan(preset: str):
    """One small generated pillar-strut plan per preset (made once per module)."""
    if preset not in _PLANS:
        prof = _prof(preset)
        _PLANS[preset] = (L.lattice("pillar_strut", prof, **LP.lattice_kwargs("pillar_strut", _values(**SMALL))),
                          prof)
    return _PLANS[preset]


def _run(fn, *a, **k):
    """fn(*a, **k) on a thread: (thread, out) — out holds ("ok", value) or ("err", exception)."""
    out: list = []

    def go():
        try:
            out.append(("ok", fn(*a, **k)))
        except BaseException as exc:                    # noqa: BLE001 — the test reads it
            out.append(("err", exc))
    t = threading.Thread(target=go, name="test-v19-worker", daemon=True)
    t.start()
    return t, out


# --------------------------------------------------------------------------------------------- the steps
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_electrode_metrics_stop_at_the_next_layer_once_cancelled(monkeypatch, preset):
    """`electrode_metrics` with a token: cancelled during its first tread between two layers, it makes no second
    one and raises the token's exception; with a token never cancelled it gives what it gives without one."""
    from ajslice import electrode as E
    from ajslice.gui.tasks import CancelToken, JobCancelled
    plan, prof = _small_plan(preset)
    ref = E.electrode_metrics(plan, prof)
    assert E.electrode_metrics(plan, prof, cancel=CancelToken()) == ref
    full = _Count(E._overlap_area)
    monkeypatch.setattr(E, "_overlap_area", full)
    E.electrode_metrics(plan, prof)
    assert full.calls >= 2, full.calls                                     # the plan has treads to measure
    gate = _Gate(E._overlap_area.fn, thread="test-v19-worker")
    monkeypatch.setattr(E, "_overlap_area", gate)
    tok = CancelToken()
    t, out = _run(E.electrode_metrics, plan, prof, cancel=tok)
    assert gate.entered.wait(CANCEL_BOUND_S)
    tok.cancel()
    gate.go.set()
    t.join(CANCEL_BOUND_S)
    assert not t.is_alive()
    assert out and out[0][0] == "err" and isinstance(out[0][1], JobCancelled), out
    assert gate.calls == 1 < full.calls, (gate.calls, full.calls)


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_print_time_stops_before_the_deposition_time_once_cancelled(monkeypatch, preset):
    """`print_time_estimate` with a token: cancelled while it walks the travel, it never computes the deposition
    time; never cancelled, it gives what it gives without one."""
    import ajslice.lisp.order as O
    import ajslice.pipeline as PL
    from ajslice.gui.tasks import CancelToken, JobCancelled
    plan, _prof_ = _small_plan(preset)
    ref = L.print_time_estimate(plan)
    assert L.print_time_estimate(plan, cancel=CancelToken()) == ref
    gate = _Gate(O.plan_travel, thread="test-v19-worker")
    block = _Count(PL.print_time_block)
    monkeypatch.setattr(O, "plan_travel", gate)
    monkeypatch.setattr(PL, "print_time_block", block)
    tok = CancelToken()
    t, out = _run(L.print_time_estimate, plan, cancel=tok)
    assert gate.entered.wait(CANCEL_BOUND_S)
    tok.cancel()
    gate.go.set()
    t.join(CANCEL_BOUND_S)
    assert not t.is_alive()
    assert out and out[0][0] == "err" and isinstance(out[0][1], JobCancelled), out
    assert block.calls == 0


# --------------------------------------------------------------------------------------------- the app
def _lattice_card(win, preset: str, values: dict):
    """Parametric › Lattice › pillar-strut with `values`, the three values confirmed at `preset`."""
    if preset == "300":
        win.settings.set_values({"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0}, nozzle=300)
    else:
        win.settings.set_nozzle(preset)
    win.settings.confirm.setChecked(True)
    pump(0.3)
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("lattice", emit=True)
    pump(0.05)
    lp = sc.lattice
    lp.set_family("pillar_strut")
    f = lp.form()
    for k, v in values.items():
        f.set_value(k, v)
    pump(0.2)
    return lp


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_a_cancelled_generate_stops_within_the_bound_and_its_result_is_not_applied(win, monkeypatch, preset):
    """Generate a small lattice in the window; cancel it while it measures the electrode (a step that ran on after
    a cancel before 1.9): its thread ends within the bound, the next steps never run, and nothing is shown."""
    from ajslice import electrode as E
    lp = _lattice_card(win, preset, SMALL)
    gate = _Gate(E._overlap_area, thread="ajslice-gui-generate")
    pt = _Count(L.print_time_estimate)                      # (the card's own estimate calls it too, on its thread)
    monkeypatch.setattr(E, "_overlap_area", gate)
    monkeypatch.setattr(L, "print_time_estimate", pt)
    before = win.ps
    assert win._plans.get("param") is None
    win._update_action()
    win.generate()
    job = win.bg.job("generate")
    assert job is not None and job.running
    assert wait(gate.entered.is_set, 600), "the Generate never reached the electrode metrics"
    assert win.cancel_generate()
    t0 = time.monotonic()
    gate.go.set()
    assert job.join(CANCEL_BOUND_S), "the cancelled Generate did not stop"
    took = time.monotonic() - t0
    print(f"cancelled Generate ({preset}) ended {took:.2f} s after its cancel (reported, bound {CANCEL_BOUND_S:g} s)")
    assert gate.calls == 1 and "ajslice-gui-generate" not in pt.threads, (gate.calls, pt.threads)
    assert not any(t.name == "ajslice-gui-generate" and t.is_alive() for t in threading.enumerate())
    win.bg.wait_idle(10)
    pump(0.3)
    assert win.bg.job("generate") is None and win.ps is before and win._plans.get("param") is None
    assert lp.generated is None
    assert any("cancelled" in t.text.text() for t in win.toasts.toasts())


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_closing_the_window_during_a_generate_waits_for_its_thread(qapp, tmp_path, monkeypatch, preset):
    """The app's default 10 × 10 lattice (minutes uncancelled) generating; the window closes: the close returns
    within the bound and no Generate thread is left alive."""
    from ajslice.gui import tasks as TK
    from ajslice.tests.test_gui_app import _build_win
    monkeypatch.setattr(TK, "SHUTDOWN_WAIT_S", CLOSE_BOUND_S)
    w = _build_win(tmp_path, monkeypatch)
    try:
        _lattice_card(w, preset, LONG)
        w._update_action()
        w.generate()
        job = w.bg.job("generate")
        assert job is not None and job.running
        pump(1.0)
        assert job.running                                    # still working: the close meets a running Generate
    finally:
        w.dialogs.ask = lambda *a, **k: "discard"
        t0 = time.monotonic()
        w.close()
        took = time.monotonic() - t0
    print(f"window closed during a Generate ({preset}) in {took:.2f} s (reported, bound {CLOSE_BOUND_S:g} s)")
    assert took < CLOSE_BOUND_S
    assert not job._thread.is_alive()
    assert not any(t.name == "ajslice-gui-generate" and t.is_alive() for t in threading.enumerate())
    assert job._thread not in TK.live_workers()
    from PySide6.QtCore import QCoreApplication, QEvent
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(0.05)


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_an_uncancelled_generate_gives_the_same_result_with_or_without_a_token(preset):
    """The app's Generate of a small lattice with a token that is never cancelled, and without one: the same plan,
    header, electrode metrics, print time, statuses and the same .lsp; the card's estimate likewise."""
    from ajslice.gui.tasks import CancelToken
    from ajslice.services import helpers as H
    prof = _prof(preset)
    vals = _values(**SMALL)

    def facts(g):
        plan = g["plan"]
        b = H.build_exports(plan, g["summary"])
        assert not b.errors, b.errors
        return (b.lsp, b.plan_json, list(plan.extra_header), plan.lattice_info.get("metrics"),
                plan.lattice_info.get("print_time"), [(f.severity, f.code, f.message) for f in plan.flags],
                [repr(s) for s in g["status"].get("statuses") or []],
                g["key"])
    a = facts(LP.generate_lattice("pillar_strut", vals, prof, None))
    b = facts(LP.generate_lattice("pillar_strut", vals, prof, None, cancel_token=CancelToken()))
    assert a == b
    assert LP.estimate("pillar_strut", prof, vals) == LP.estimate("pillar_strut", prof, vals,
                                                                  cancel_token=CancelToken())


# --------------------------------------------------------------------------------------------- the pools
def _spin(s, cancel_token=None):
    t0 = time.monotonic()
    while time.monotonic() - t0 < s:
        if cancel_token is not None:
            cancel_token.check()
        time.sleep(0.005)
    return "spun"


def test_shutdown_cancels_its_jobs_and_waits_for_their_threads(qapp):
    """A pool's jobs (the current one and one it superseded) and a running pool call: `shutdown` cancels the jobs and
    returns once every thread has ended, with nothing left to name."""
    from ajslice.gui.tasks import Background, JobCancelled
    bg = Background(max_workers=1)
    done = []
    bg.submit_job("a", _spin, 60.0, on_done=done.append)
    first = bg.job("a")
    bg.submit_job("a", _spin, 60.0, on_done=done.append)            # supersedes (and cancels) the first
    second = bg.job("a")
    bg.submit("b", time.sleep, 0.3)
    t0 = time.monotonic()
    left = bg.shutdown()
    assert left == [] and time.monotonic() - t0 < CANCEL_BOUND_S
    assert not first._thread.is_alive() and not second._thread.is_alive()
    assert isinstance(second.future.exception(timeout=0), JobCancelled) and done == []


def test_a_job_that_does_not_end_in_time_is_named_in_the_log_and_joined_later(qapp, caplog):
    """A job that never looks at its token, still running after the wait: `shutdown` names it in the log (never
    silently); the app-level `join_workers` waits for it afterwards."""
    from ajslice.gui import tasks as TK
    release = threading.Event()
    bg = TK.Background(max_workers=1)
    bg.submit_job("stuck", lambda: release.wait(60))
    job = bg.job("stuck")
    with caplog.at_level(logging.WARNING, logger="ajslice.gui"):
        left = bg.shutdown(wait_s=0.2)
    assert left == ["ajslice-gui-stuck"] and job._thread.is_alive()
    assert any("ajslice-gui-stuck" in r.getMessage() and "still running" in r.getMessage() for r in caplog.records)
    assert job._thread in TK.live_workers()
    release.set()
    assert TK.join_workers(CANCEL_BOUND_S) == [] and not job._thread.is_alive()
    assert job._thread not in TK.live_workers()


def test_a_cancel_drops_a_result_that_finished_but_was_not_yet_shown(qapp):
    """A job that has just finished (its result not yet delivered) and is then cancelled: its result is never shown,
    and `cancel` says it stopped something."""
    from ajslice.gui.tasks import Background
    bg = Background(max_workers=1)
    done, failed = [], []
    try:
        bg.submit_job("quick", lambda: "made", on_done=done.append, on_error=failed.append)
        job = bg._jobs["quick"][1]
        assert job.join(CANCEL_BOUND_S) and job.future.done()               # finished, not yet polled
        assert bg.cancel("quick") is True
        assert bg.wait_idle(CANCEL_BOUND_S)
        pump(0.1)
        assert done == [] and failed == [] and not bg.busy("quick")
        assert bg.cancel("quick") is False                                   # nothing left to stop
    finally:
        bg.shutdown()


def test_the_close_wait_is_registered():
    from ajslice import assumptions as AS
    from ajslice.gui import tasks as TK
    a = AS.find("SHUTDOWN_WAIT_S", "ajslice.gui.tasks")
    assert a is not None and a.value() == TK.SHUTDOWN_WAIT_S and "[ASSUMED]" in a.source and a.group == "inner"
