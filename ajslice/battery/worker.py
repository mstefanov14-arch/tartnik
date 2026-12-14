"""
ajslice.battery.worker — the battery check in its own process, with progress and cancel (v1.2).

Same pattern as ``optimize/worker.py`` (read there for the reasons): one **spawn** process per run on every OS, a
queue for progress and the result, a reader thread in the app (never the GUI thread), cancel = terminate then kill
after `CANCEL_GRACE_S` (2 s), a crash of the worker never reaches the app, and the worker exits if the app vanishes.
PyBaMM is imported only inside the worker (telemetry off first, see `_env`), so the app's start-up is unchanged and
a PyBaMM failure cannot take the app down.  Windows: the child is ``pythonw.exe`` when the app is windowless.

    job = start(tiers, params, c_rates=..., find_critical=True, tier_rate=1.0, on_progress=fn, on_done=fn)
    job.snapshot() / job.cancel() / job.wait(timeout) / job.result / job.status / job.error

``on_progress(fraction, text)`` and ``on_done(job)`` are called from the reader thread.  Qt-free.
"""
from __future__ import annotations

import os
import queue as _queue
import sys
import threading
import time
import traceback
from typing import Any, Callable, Optional

CANCEL_GRACE_S = 2.0
PARENT_WATCH_S = 1.0
DRAIN_S = 1.0


def _child_executable() -> Optional[str]:
    exe = sys.executable or ""
    if sys.platform != "win32" or not exe:
        return None
    base = os.path.basename(exe).lower()
    if base == "pythonw.exe":
        return exe
    if base == "python.exe" and (sys.stdout is None or getattr(sys.stdout, "name", "") == os.devnull):
        w = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.isfile(w):
            return w
    return None


def get_context():
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    exe = _child_executable()
    if exe:
        ctx.set_executable(exe)
    return ctx


def _watch_parent() -> None:
    import multiprocessing as mp

    parent = mp.parent_process()
    if parent is None:
        return
    while True:
        time.sleep(PARENT_WATCH_S)
        try:
            alive = parent.is_alive()
        except Exception:
            alive = True
        if not alive:
            os._exit(3)


def _child_main(q, payload: dict) -> None:
    threading.Thread(target=_watch_parent, daemon=True).start()
    try:
        q.put(("hello", time.monotonic()))
        from . import _env

        _env.disable_telemetry()
        if payload.get("test_sleep"):          # test hook: a worker that is busy for a while (cancel timing)
            time.sleep(float(payload["test_sleep"]))
        from . import model

        last = [0.0]

        def progress(frac, text):
            now = time.monotonic()
            if now - last[0] > 0.05 or frac >= 1.0:
                last[0] = now
                q.put(("progress", float(frac), str(text)))

        res = model.evaluate(payload["tiers"], payload.get("params"), c_rates=payload["c_rates"],
                             find_critical=payload["find_critical"], progress=progress,
                             tier_rate=payload.get("tier_rate", 1.0), chemistry=payload.get("chemistry"))
        q.put(("result", res))
    except BaseException as exc:  # noqa: BLE001
        q.put(("error", f"{exc.__class__.__name__}: {exc}", traceback.format_exc()))


class BatteryJob:
    """One battery check in a spawned worker.  `status`: running -> done | cancelled | error | crashed."""

    def __init__(self, payload: dict, *, on_progress: Optional[Callable] = None, on_done: Optional[Callable] = None,
                 ctx=None) -> None:
        self.status = "running"
        self.result: Any = None
        self.error: Optional[str] = None
        self.traceback = ""
        self.exitcode: Optional[int] = None
        self.fraction, self.message = 0.0, "starting the battery model"
        self.t0 = time.monotonic()
        self.t_end: Optional[float] = None
        self.cancel_s: Optional[float] = None
        self._on_progress, self._on_done = on_progress, on_done
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._cancel_req: Optional[float] = None
        ctx = ctx or get_context()
        self._q = ctx.Queue()
        self.proc = ctx.Process(target=_child_main, args=(self._q, payload), name="ajslice-battery", daemon=True)
        self.proc.start()
        self.pid = self.proc.pid
        threading.Thread(target=self._read, name="ajslice-battery-reader", daemon=True).start()

    @property
    def running(self) -> bool:
        return self.status in ("running", "cancelling")

    def elapsed_s(self) -> float:
        return (self.t_end if self.t_end is not None else time.monotonic()) - self.t0

    def snapshot(self) -> dict:
        with self._lock:
            return dict(status=self.status, fraction=self.fraction, message=self.message,
                        elapsed_s=self.elapsed_s(), error=self.error, exitcode=self.exitcode)

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._done.wait(timeout)

    def cancel(self) -> bool:
        """End the worker at once (terminate, kill after 2 s).  Returns immediately; True when it was running."""
        with self._lock:
            if self.status != "running":
                return False
            self.status = "cancelling"
            self._cancel_req = time.monotonic()
            self.message = "cancelling"
        threading.Thread(target=self._stop, name="ajslice-battery-stop", daemon=True).start()
        return True

    def _stop(self) -> None:
        p = self.proc
        try:
            p.terminate()
            p.join(CANCEL_GRACE_S)
            if p.is_alive():
                p.kill()
                p.join(5.0)
        except Exception:
            pass
        self._finish("cancelled")

    def _finish(self, status: str) -> None:
        with self._lock:
            if self._done.is_set():
                return
            self.status = status
            self.t_end = time.monotonic()
            if status == "cancelled" and self._cancel_req is not None:
                self.cancel_s = self.t_end - self._cancel_req
            self._done.set()
        if self._on_done:
            try:
                self._on_done(self)
            except Exception:
                pass

    def _read(self) -> None:
        got = False
        while not self._done.is_set():
            try:
                msg = self._q.get(timeout=0.2)
            except _queue.Empty:
                if not self.proc.is_alive():
                    deadline = time.monotonic() + DRAIN_S
                    while time.monotonic() < deadline and not got:
                        try:
                            got = self._take(self._q.get(timeout=0.1))
                        except _queue.Empty:
                            pass
                    if not self._done.is_set():
                        self.exitcode = self.proc.exitcode
                        self.error = (f"the battery model stopped unexpectedly (exit code {self.exitcode}) - "
                                      "the app is fine")
                        self._finish("crashed")
                    return
                continue
            if self._take(msg):
                return

    def _take(self, msg: tuple) -> bool:
        kind = msg[0]
        if kind == "progress":
            with self._lock:
                if self.status == "cancelling":
                    return False
                self.fraction, self.message = msg[1], msg[2]
            if self._on_progress:
                try:
                    self._on_progress(msg[1], msg[2])
                except Exception:
                    pass
            return False
        if kind == "result":
            self.result = msg[1]
            self._finish("done")
            return True
        if kind == "error":
            self.error, self.traceback = msg[1], msg[2]
            self._finish("error")
            return True
        return False


def start(tiers: list[dict], params: Optional[dict] = None, *, c_rates=None, find_critical: bool = True,
          tier_rate: float = 1.0, on_progress: Optional[Callable] = None, on_done: Optional[Callable] = None,
          _test_sleep: float = 0.0, chemistry: Optional[str] = None) -> BatteryJob:
    """1.9 (E5b): `chemistry` names the parameter set (None = LFP); a set that may not run is refused here, before a
    process starts (`chemistry.Unrunnable`)."""
    from .model import DEFAULT_RATES
    from . import chemistry as CH

    if chemistry:
        CH.require_runnable(chemistry)
    payload = dict(tiers=tiers, params=params, c_rates=tuple(c_rates or DEFAULT_RATES), find_critical=find_critical,
                   tier_rate=tier_rate, chemistry=chemistry)
    if _test_sleep:
        payload["test_sleep"] = _test_sleep
    return BatteryJob(payload, on_progress=on_progress, on_done=on_done)
