"""
ajslice.gui.tasks — background work for the desktop app without blocking the UI thread (v0.8, module).

`Background.submit(slot, fn, *args, on_done=…, on_error=…)` runs `fn` in a small thread pool; a QTimer on the main
thread delivers the result to `on_done(result)` (or the exception to `on_error(exc)`) — so callbacks may touch widgets.
Each `slot` names one kind of work ("mesh", "suggest", "estimate", "generate", …): a newer submit to the same slot
supersedes the older one (its result is dropped when it arrives), so the UI always shows the latest inputs.

The slice itself does not go through here: it is an `ajslice.services.jobs.SliceJob` (its own thread, progress, cancel),
polled by the window.

`submit_job(slot, fn, …)` runs `fn` on its own daemon thread (a `ThreadJob`) with a cooperative `CancelToken`
(`self.cancel_event` / `self.cancel_token`) so `cancel(slot)` signals cancellation safely without async bytecode
exceptions. The result of a cancelled job is never delivered.
"""
from __future__ import annotations

import inspect
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional

from PySide6.QtCore import QCoreApplication, QEventLoop, QObject, QTimer, Signal


class JobCancelled(BaseException):
    """Raised when a cooperative ThreadJob observes cancellation (a BaseException: `except Exception` in the work
    never swallows it)."""


class CancelToken:
    """Cooperative cancellation token backed by a ``threading.Event``."""

    def __init__(self, event: Optional[threading.Event] = None) -> None:
        self.event = event or threading.Event()

    @property
    def cancelled(self) -> bool:
        return self.event.is_set()

    def is_set(self) -> bool:
        return self.event.is_set()

    def cancel(self) -> None:
        self.event.set()

    def check(self) -> None:
        if self.event.is_set():
            raise JobCancelled()


class ThreadJob:
    """`fn(*args, **kw)` on a dedicated daemon thread with a cooperative `CancelToken` (`cancel_event`);
    `future` holds the result; `cancel()` sets `cancel_event` and resolves `future` with `JobCancelled`."""

    def __init__(self, fn: Callable[..., Any], *args, name: str = "ajslice-gui-job", **kw) -> None:
        self.future: Future = Future()
        self._fn, self._args, self._kw = fn, args, kw
        self._lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.cancel_token = CancelToken(self.cancel_event)
        self.cancelled = False
        self.started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        with self._lock:
            if self.cancelled or self.future.done():
                return
            if not self.future.set_running_or_notify_cancel():
                return
        ok, value = False, None
        try:
            self.cancel_token.check()
            kw = dict(self._kw)
            if "cancel_token" not in kw:
                try:
                    sig = inspect.signature(self._fn)
                except (TypeError, ValueError):
                    sig = None
                if sig is not None and "cancel_token" in sig.parameters:
                    kw["cancel_token"] = self.cancel_token
            value, ok = self._fn(*self._args, **kw), True
        except BaseException as exc:                # noqa: BLE001 — delivered through the future
            value, ok = exc, False
        with self._lock:
            if self.future.done():
                return
            if self.cancelled:
                self.future.set_exception(JobCancelled())
            elif ok:
                self.future.set_result(value)
            else:
                self.future.set_exception(value)

    @property
    def running(self) -> bool:
        return not self.future.done()

    def elapsed_s(self) -> float:
        return time.monotonic() - self.started

    def cancel(self) -> bool:
        """Signal cooperative cancellation: True when it was still running (`future` holds `JobCancelled`)."""
        with self._lock:
            if self.cancelled or self.future.done():
                return False
            self.cancelled = True
            self.cancel_event.set()
            if not self.future.done():
                self.future.set_exception(JobCancelled())
            return True

    def join(self, timeout: Optional[float] = None) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()


class Background(QObject):
    """A thread pool + main-thread delivery, latest-wins per slot."""

    busyChanged = Signal(str, bool)          # slot, busy

    def __init__(self, parent: Optional[QObject] = None, max_workers: int = 2, poll_ms: int = 25) -> None:
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ajslice-gui")
        self._pending: list[tuple[Future, str, int, Optional[Callable], Optional[Callable]]] = []
        self._gen: dict[str, int] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(poll_ms)
        self._timer.timeout.connect(self._poll)
        self._closed = False
        self._jobs: dict[str, tuple[int, ThreadJob]] = {}

    # ------------------------------------------------------------------ API
    def submit(self, slot: str, fn: Callable[..., Any], *args, on_done: Optional[Callable[[Any], None]] = None,
               on_error: Optional[Callable[[BaseException], None]] = None, **kw) -> int:
        """Run fn(*args, **kw) in the pool; returns the generation number of this request for `slot`."""
        if self._closed:
            raise RuntimeError("Background is shut down")
        gen = self._gen.get(slot, 0) + 1
        self._gen[slot] = gen
        was_busy = self.busy(slot)
        fut = self._pool.submit(fn, *args, **kw)
        self._pending.append((fut, slot, gen, on_done, on_error))
        if not self._timer.isActive():
            self._timer.start()
        if not was_busy:
            self.busyChanged.emit(slot, True)
        return gen

    def submit_job(self, slot: str, fn: Callable[..., Any], *args, on_done: Optional[Callable[[Any], None]] = None,
                   on_error: Optional[Callable[[BaseException], None]] = None, **kw) -> int:
        """Like `submit`, on a dedicated thread that `cancel(slot)` can stop (v1.1 G2: the lattice Generate)."""
        if self._closed:
            raise RuntimeError("Background is shut down")
        old = self._jobs.get(slot)
        if old is not None:
            old[1].cancel()                              # a newer request: the older one stops (it is superseded)
        gen = self._gen.get(slot, 0) + 1
        self._gen[slot] = gen
        was_busy = self.busy(slot)
        job = ThreadJob(fn, *args, name=f"ajslice-gui-{slot}", **kw)
        self._jobs[slot] = (gen, job)
        self._pending.append((job.future, slot, gen, on_done, on_error))
        if not self._timer.isActive():
            self._timer.start()
        if not was_busy:
            self.busyChanged.emit(slot, True)
        return gen

    def job(self, slot: str) -> Optional[ThreadJob]:
        """The CURRENT ThreadJob of `slot` (None when it finished or was superseded)."""
        hit = self._jobs.get(slot)
        if hit is None or hit[0] != self._gen.get(slot) or not hit[1].running:
            return None
        return hit[1]

    def cancel(self, slot: str) -> bool:
        """Stop the running job of `slot` (a `submit_job`) and drop its result. True when something was running."""
        hit = self._jobs.pop(slot, None)
        if hit is None or not hit[1].running:
            return False
        hit[1].cancel()
        self.supersede(slot)
        return True

    def supersede(self, slot: str) -> None:
        """Drop the result of whatever runs in `slot` now (it still finishes in its thread)."""
        self._gen[slot] = self._gen.get(slot, 0) + 1
        self.busyChanged.emit(slot, False)

    def current(self, slot: str) -> int:
        return self._gen.get(slot, 0)

    def busy(self, slot: Optional[str] = None) -> bool:
        """Whether a CURRENT request of `slot` (any slot when None) is still running."""
        for fut, s, g, _, _ in self._pending:
            if (slot is None or s == slot) and g == self._gen.get(s) and not fut.done():
                return True
        return False

    def wait_idle(self, timeout_s: float = 60.0) -> bool:
        """Process events until no request is pending (tests, headless screenshots). True when idle."""
        t0 = time.monotonic()
        app = QCoreApplication.instance()
        while self._pending and time.monotonic() - t0 < timeout_s:
            if app is not None:
                app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            self._poll()
            time.sleep(0.005)
        if app is not None:
            app.processEvents()
        return not self._pending

    def shutdown(self) -> None:
        self._closed = True
        self._timer.stop()
        for _g, job in list(self._jobs.values()):
            job.cancel()
        self._jobs.clear()
        self._pending.clear()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ delivery
    def _poll(self) -> None:
        if not self._pending:
            self._timer.stop()
            return
        keep = []
        done = []
        for item in self._pending:
            (done if item[0].done() else keep).append(item)
        self._pending = keep
        for fut, slot, gen, on_done, on_error in done:
            if gen != self._gen.get(slot):
                continue                                    # superseded: a newer request owns the slot
            exc = fut.exception()
            if not self.busy(slot):
                self.busyChanged.emit(slot, False)
            if exc is not None:
                if on_error is not None:
                    on_error(exc)
                continue
            if on_done is not None:
                on_done(fut.result())
        if not self._pending:
            self._timer.stop()
