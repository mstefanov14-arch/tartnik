"""work-package (2026-11-16): where a GUI test file's time goes, by phase — a pytest plugin, kept out of the product.

    cd TREE && PYTHONPATH=$PWD:$PWD/kit QT_QPA_PLATFORM=offscreen T6_PHASES_OUT=out.json \
        python -m pytest -p no:cacheprovider -p gui_phases ajslice/tests/<file>.py

How: a sampler thread looks at the main thread every SAMPLE_S and puts the interval in ONE bucket, so the buckets add
up to the main thread's wall time. Wrappers (installed after collection, on the product's and the tests' helpers,
wherever a test module imported them by name) keep a stack of what the main thread is inside and count calls:

  window      making a window / workspace / Echem page (MainWindow, Workspace, EchemPage __init__)
  teardown    closing and deleting (closeEvent, the tests' close helpers, shared-window resets, DeferredDelete)
  grab        rendering to an image (QWidget.grab, demo._grab, Workspace.grab_png)
  load/slice/optimize (main)   the pipeline called on the main thread
  wait        pump / wait / settle / wait_idle / qWait / time.sleep on the main thread, split into
                events   Qt event processing inside the wait (callbacks, painting)
                for X    sleeping while background work X runs (a worker thread busy, or a child process alive)
                idle     sleeping while nothing runs (fixed sleeps, timers, timeouts waited out)
  test code   everything else on the main thread (the test's own work, fixtures, collection excluded)

Priority when nested: teardown > window > grab > main-thread pipeline > wait. Background work is named by the
Background slot that submitted it (mapped to load / estimates / echem / generate …), the slice thread, or a child
process (the optimizer's spawned worker, the battery model). Output: JSON + a markdown table (phase, seconds, share,
calls) and the five tests with the most seconds in each phase. Numbers it produces are (ours).
"""
from __future__ import annotations

import functools
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

SAMPLE_S = 0.01
_MAIN = threading.main_thread().ident
_stack: list[str] = []                  # main thread only
_calls: dict = defaultdict(int)
_secs: dict = defaultdict(float)
_per_test: dict = defaultdict(lambda: defaultdict(float))
_slot_of: dict = {}                     # worker thread ident -> slot name while it runs a Background request
_cur_test = ["(collection / session)"]
_stop = threading.Event()

SLOT_PHASE = {"mesh": "load", "thumb": "load", "library": "load", "project": "load", "design": "load",
              "estimate": "estimates", "estimate_sugg": "estimates", "sizes": "estimates", "size_check": "estimates",
              "suggest": "estimates", "overhang": "estimates", "closest_view": "estimates",
              "prep": "echem", "cut": "echem", "cell": "echem", "generate": "lattice generate",
              "electrode": "echem", "report": "report", "diagnose": "report", "calib_one": "calibration"}
IDLE_FUNCS = {"wait", "_wait_for_tstate_lock", "get", "sleep", "select", "poll", "_worker", "_bootstrap_inner",
              "acquire", "join", "read", "recv", "recv_bytes", "_recv", "_recv_bytes", "readinto", "_poll", "_read"}


def _push(tag):
    if threading.get_ident() == _MAIN:
        _stack.append(tag)
        return True
    return False


def _wrap(fn, tag, count=True):
    if getattr(fn, "_t6_wrapped", False):
        return fn

    @functools.wraps(fn)
    def w(*a, **k):
        outer = tag not in _stack
        mine = _push(tag)
        if mine and count and outer:
            _calls[tag] += 1                    # outermost calls only (a window's workspace is part of the window)
        try:
            return fn(*a, **k)
        finally:
            if mine:
                _stack.pop()
    w._t6_wrapped = True
    w._t6_orig = fn
    return w


def _busy_thread_kind(tid, frame, names) -> str | None:
    if tid == _MAIN or frame is None:
        return None
    name = names.get(tid, "")
    if name.startswith(("t6-sampler", "posthog", "ajslice-progress-heartbeat", "ajslice-worker-parent-watch")):
        return None
    if frame.f_code.co_name in IDLE_FUNCS and tid not in _slot_of:
        return None
    if frame.f_code.co_name in ("wait", "_wait_for_tstate_lock", "get", "select") and frame.f_back is not None \
            and frame.f_back.f_code.co_name in ("_worker", "get", "wait"):
        return None
    if name.startswith("ajslice-slice"):
        return "slice"
    if tid in _slot_of:
        s = _slot_of[tid]
        return SLOT_PHASE.get(s, s)
    if name.startswith("ajslice-coverage"):
        return "coverage"
    if name.startswith("ajslice-battery"):
        return None                     # the reader thread; the child process is counted below
    if name.startswith("ajslice-"):
        return name.split("ajslice-", 1)[1].split("_")[0]
    return None


def _children() -> list[str]:
    out = []
    try:
        for t in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{t}/children") as fh:
                out += fh.read().split()
    except OSError:
        pass
    kinds = []
    for pid in out:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
        except OSError:
            continue
        if b"resource_tracker" in cmd or b"forkserver" in cmd:
            continue                    # multiprocessing's helpers, alive for the whole session
        kinds.append("child process (optimizer / battery)" if b"multiprocessing" in cmd else "child process")
    return kinds


def _bucket() -> str:
    st = list(_stack)
    for tag in ("teardown", "window", "grab"):
        if tag in st:
            return tag
    for tag in ("optimize (main)", "slice (main)", "load (main)"):
        if tag in st:
            return tag
    if "wait" in st:
        if "events" in st:
            return "wait: events"
        frames = sys._current_frames()
        names = {t.ident: t.name for t in threading.enumerate()}
        kinds = sorted({k for tid, f in frames.items() if (k := _busy_thread_kind(tid, f, names))})
        kinds += sorted(set(_children()))
        return f"wait: for {kinds[0]}" if kinds else "wait: idle"
    if "events" in st:
        return "events (outside waits)"
    return "test code"


def _sampler():
    last = time.perf_counter()
    while not _stop.wait(SAMPLE_S):
        now = time.perf_counter()
        dt, last = now - last, now
        b = _bucket()
        _secs[b] += dt
        _per_test[b][_cur_test[0]] += dt


def _patch_everywhere(orig, new):
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            if v is orig:
                try:
                    setattr(mod, k, new)
                except Exception:
                    pass


def _install():
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QWidget
    from PySide6.QtTest import QTest
    import ajslice.gui.demo as D
    import ajslice.gui.tasks as TK
    from ajslice.gui import window as W, workspace as WS, echem_page as EP
    from ajslice import pipeline as P

    # class methods
    for cls, meth, tag in ((W.MainWindow, "__init__", "window"), (WS.Workspace, "__init__", "window"),
                           (EP.EchemPage, "__init__", "window"), (W.MainWindow, "closeEvent", "teardown"),
                           (W.MainWindow, "open_model", "load (main)"), (WS.Workspace, "grab_png", "grab"),
                           (TK.Background, "wait_idle", "wait")):
        setattr(cls, meth, _wrap(getattr(cls, meth), tag))
    for cls, meth, tag in ((QWidget, "grab", "grab"),):
        setattr(cls, meth, _wrap(getattr(cls, meth), tag))
    QTest.qWait = staticmethod(_wrap(QTest.qWait, "wait")) if isinstance(QTest.__dict__.get("qWait"), staticmethod) \
        else _wrap(QTest.qWait, "wait")
    pe = QCoreApplication.processEvents
    QCoreApplication.processEvents = staticmethod(_wrap(pe, "events", count=False))
    spe = QCoreApplication.sendPostedEvents

    def send_posted(*a, **k):
        from PySide6.QtCore import QEvent
        tag = "teardown" if len(a) > 1 and a[1] == QEvent.Type.DeferredDelete else "events"
        mine = _push(tag)
        if mine and tag == "teardown":
            _calls["teardown"] += 1
        try:
            return spe(*a, **k)
        finally:
            if mine:
                _stack.pop()
    QCoreApplication.sendPostedEvents = staticmethod(send_posted)

    # Background requests: name the worker thread by its slot while it runs
    for meth in ("submit", "submit_job"):
        orig = getattr(TK.Background, meth)

        def sub(self, slot, fn, *a, _orig=orig, **k):
            @functools.wraps(fn)
            def run(*aa, **kk):
                tid = threading.get_ident()
                _slot_of[tid] = slot
                try:
                    return fn(*aa, **kk)
                finally:
                    _slot_of.pop(tid, None)
            _calls[f"bg:{SLOT_PHASE.get(slot, slot)}"] += 1
            return _orig(self, slot, run, *a, **k)
        setattr(TK.Background, meth, sub)

    # module functions, wherever imported by name
    sleep = time.sleep

    def main_sleep(s):
        if threading.get_ident() == _MAIN:
            _stack.append("wait")
            _calls["time.sleep (main)"] += 1
            try:
                return sleep(s)
            finally:
                _stack.pop()
        return sleep(s)
    time.sleep = main_sleep
    targets = [(D.pump, "wait"), (D.wait, "wait"), (D.settle, "wait"), (D._grab, "grab"),
               (P.slice_stl, "slice (main)")]
    try:
        from ajslice.tests.blind import test_v08_gui_common as G
        targets += [(G.pump, "wait"), (G.wait, "wait"), (G.settle, "wait"), (G.close_window, "teardown"),
                    (G.make_window, "window")]
    except Exception:
        pass
    try:
        from ajslice.optimize import candidates as OC
        targets += [(OC.optimize, "optimize (main)")]
    except Exception:
        pass
    for mod in list(sys.modules.values()):           # each test module's own close / window helpers
        name = getattr(mod, "__name__", "")
        if not name.startswith("ajslice.tests."):
            continue
        for fname, tag in (("_close", "teardown"), ("close_window", "teardown"), ("_window", "window"),
                           ("make_window", "window"), ("pump", "wait"), ("wait", "wait"), ("settle", "wait")):
            f = getattr(mod, fname, None)
            if callable(f) and getattr(f, "__module__", "") == name and not getattr(f, "_t6_wrapped", False):
                targets.append((f, tag))
    try:
        from ajslice.tests import test_v17_t4 as K
        for cls_name, meths in (("SharedWindow", ("discard", "finish", "release", "_reset")),):
            cls = getattr(K, cls_name, None)
            for m in meths:
                if cls is not None and callable(getattr(cls, m, None)):
                    setattr(cls, m, _wrap(getattr(cls, m), "teardown"))
    except Exception:
        pass
    seen = set()
    for f, tag in targets:
        if id(f) in seen:
            continue
        seen.add(id(f))
        _patch_everywhere(f, _wrap(f, tag))


def pytest_collection_finish(session):
    if os.environ.get("QT_QPA_PLATFORM") is None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    _install()
    threading.Thread(target=_sampler, name="t6-sampler", daemon=True).start()


def pytest_runtest_setup(item):
    _cur_test[0] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    _stop.set()
    time.sleep(SAMPLE_S * 3)
    total = sum(_secs.values())
    out = os.environ.get("T6_PHASES_OUT")
    rows = sorted(_secs.items(), key=lambda kv: -kv[1])
    tag_calls = {"window": "window", "teardown": "teardown", "grab": "grab", "load (main)": "load (main)",
                 "slice (main)": "slice (main)", "optimize (main)": "optimize (main)"}
    lines = ["| phase | seconds (ours) | share | calls |", "|---|---:|---:|---:|"]
    for b, s in rows:
        c = _calls.get(tag_calls.get(b, ""), "")
        if b.startswith("wait: for "):
            k = b[len("wait: for "):]
            c = _calls.get(f"bg:{k}", "")
        lines.append(f"| {b} | {s:.1f} | {100 * s / max(total, 1e-9):.1f} % | {c} |")
    lines.append(f"| **total (main thread, from the end of collection)** | {total:.1f} | 100 % | |")
    data = {"total_s": total, "phases": dict(rows), "calls": dict(_calls),
            "top_tests": {b: sorted(((t, round(v, 2)) for t, v in d.items()), key=lambda x: -x[1])[:5]
                          for b, d in _per_test.items()}}
    text = "\n".join(lines) + "\n\ncalls: " + ", ".join(f"{k} {v}" for k, v in sorted(_calls.items())) + "\n"
    if out:
        Path(out).write_text(json.dumps(data, indent=1), encoding="utf-8")
        Path(out).with_suffix(".md").write_text(text, encoding="utf-8")
    sys.stderr.write("\n[gui_phases]\n" + text)
