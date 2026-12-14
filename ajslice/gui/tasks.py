"""
ajslice.gui.tasks — background work for the desktop app without blocking the UI thread (v0.8).

`Background.submit(slot, fn, *args, on_done=…, on_error=…)` runs `fn` in a small thread pool; a QTimer on the main
thread delivers the result to `on_done(result)` (or the exception to `on_error(exc)`) — so callbacks may touch widgets.
Each `slot` names one kind of work ("mesh", "suggest", "estimate", "generate", …): a newer submit to the same slot
supersedes the older one (its result is dropped when it arrives), so the UI always shows the latest inputs.

The slice itself does not go through here: it is an `ajslice.services.jobs.SliceJob` (its own thread, progress, cancel),
polled by the window.

`submit_job(slot, fn, …)` runs `fn` on its own daemon thread (a `ThreadJob`) with a cooperative `CancelToken`
(`self.cancel_event` / `self.cancel_token`) so `cancel(slot)` signals cancellation safely without async bytecode
exceptions. The result of a cancelled job is never delivered.

1.9 — closing waits for the work: `Background.shutdown()` cancels its jobs and then waits, at most `SHUTDOWN_WAIT_S`
in all, for the work still running to end (its jobs' threads and the pool's running calls). Every `ThreadJob` is also
kept in a module list (`track`), so `join_workers()` — called by the app's teardown once the windows are gone, and at
interpreter exit — cancels and joins any job thread still running. A thread still running after the wait (a long call
inside a native library that does not look at its token) is named in the log; it is never left running into the
interpreter's shutdown without a word. A daemon thread still inside a native call while the interpreter shuts down
can crash the process on its way out.
"""
from __future__ import annotations

import atexit
import inspect
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as _wait_futures
from typing import Any, Callable, Iterable, Optional

from PySide6.QtCore import QCoreApplication, QEventLoop, QObject, QTimer, Signal

from ..assumptions import Assumption, register

log = logging.getLogger("ajslice.gui")

#: how long closing the app waits in all for its cancelled background work to end (s). A job that checks its cancel
#: token between its steps ends well inside it; one still inside a long native call after it is named in the log
#: (ours, "a few seconds") [ASSUMED]
SHUTDOWN_WAIT_S = 5.0

register(Assumption(
    "SHUTDOWN_WAIT_S", __name__, lambda: SHUTDOWN_WAIT_S, "s",
    "how long the app, closing, waits for its cancelled background work to end before it names what still runs in "
    "the log", "ours (1.9) [ASSUMED]", "", group="inner"))

#: the job threads the app waits for when it closes: (thread, its cancel) — dead threads are dropped on each `track`
_TRACKED: list[tuple[threading.Thread, Optional[Callable[[], Any]]]] = []
_TRACK_LOCK = threading.Lock()


def track(thread: threading.Thread, cancel: Optional[Callable[[], Any]] = None) -> None:
    """Keep `thread` in the list `join_workers` cancels (with `cancel`) and joins when the app closes."""
    with _TRACK_LOCK:
        _TRACKED[:] = [(t, c) for t, c in _TRACKED if t.is_alive() and t is not thread]
        _TRACKED.append((thread, cancel))


def live_workers() -> list[threading.Thread]:
    """The tracked job threads still running."""
    with _TRACK_LOCK:
        return [t for t, _c in _TRACKED if t.is_alive()]


def wait_threads(threads: Iterable[threading.Thread], futures: Iterable[Future] = (),
                 timeout_s: float = SHUTDOWN_WAIT_S, *, what: str = "background work") -> list[str]:
    """Join `threads` and wait for `futures`, at most `timeout_s` in all. Returns the names of the threads (and the
    count of pool calls) still running after it; each is named in the log at WARNING."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    threads = [t for t in threads if t is not None and t is not threading.current_thread()]
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    futs = [f for f in futures if not f.done()]
    if futs:
        _wait_futures(futs, timeout=max(0.0, deadline - time.monotonic()))
    left = [t.name for t in threads if t.is_alive()]
    n_calls = sum(1 for f in futs if not f.done())
    if n_calls:
        left.append(f"{n_calls} pool call(s)")
    if left:
        log.warning("%s still running %.1f s after it was cancelled: %s — left to end on its own",
                    what, float(timeout_s), ", ".join(left))
    return left


def join_workers(timeout_s: float = SHUTDOWN_WAIT_S, *, cancel: bool = True) -> list[str]:
    """Every tracked job thread still running: cancelled (unless `cancel` is False) and joined, at most `timeout_s` in
    all. Returns the names of those still running after it (logged)."""
    with _TRACK_LOCK:
        live = [(t, c) for t, c in _TRACKED if t.is_alive()]
    if cancel:
        for _t, c in live:
            if c is not None:
                try:
                    c()
                except Exception:                       # noqa: BLE001 — a cancel that fails still gets its wait
                    log.debug("cancel of a background job failed", exc_info=True)
    left = wait_threads([t for t, _c in live], (), timeout_s, what="background job")
    with _TRACK_LOCK:
        _TRACKED[:] = [(t, c) for t, c in _TRACKED if t.is_alive()]
    return left


@atexit.register
def _join_at_exit() -> None:
    """The last chance before the interpreter shuts down: a job thread still running is cancelled and waited for."""
    if live_workers():
        join_workers()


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


class SliceStop:
    """1.9: one or more cancel tokens (a job's `CancelToken`, a `progress.CancelToken`) as the pipeline's ``cancel=``:
    stopped when any of them is; `check()` raises `progress.Cancelled`, as the pipeline expects, so a slice run by a
    background job stops at its next layer once the job is cancelled (Stop, a newer request, the window's close).  It
    decides nothing else: a slice that is not stopped is the same with it or without it."""

    def __init__(self, *tokens: Any) -> None:
        self.tokens = [t for t in tokens if t is not None]

    @property
    def cancelled(self) -> bool:
        return any(bool(getattr(t, "cancelled", False)) for t in self.tokens)

    def check(self) -> None:
        if self.cancelled:
            from ..progress import Cancelled
            raise Cancelled("stopped")

    def __call__(self) -> bool:
        return self.cancelled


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
        track(self._thread, self.cancel)               # 1.9: the app's close cancels and waits for it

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
        self._all_jobs: list[ThreadJob] = []         # 1.9: every job still running, superseded ones too (the close
        self._calls: list[Future] = []               # waits for them) and the pool's calls not yet ended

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
        self._calls = [f for f in self._calls if not f.done()] + [fut]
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
        self._all_jobs = [j for j in self._all_jobs if j._thread.is_alive()] + [job]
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
        """Stop the running job of `slot` (a `submit_job`) and drop its result. True when something was running —
        or (1.9) when it had just finished and its result was not yet delivered: that result is dropped too, so a
        cancelled job's result is never shown."""
        hit = self._jobs.pop(slot, None)
        if hit is None:
            return False
        gen, job = hit
        if job.running:
            job.cancel()
        elif gen != self._gen.get(slot) or not any(f is job.future for f, *_r in self._pending):
            return False                                # delivered already, or superseded: nothing left to stop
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

    def shutdown(self, wait_s: Optional[float] = None) -> list[str]:
        """Stop (`stop`), then wait at most `wait_s` (default `SHUTDOWN_WAIT_S`) for the work still running to end
        (`join`). Returns the names of what still runs after the wait (named in the log). Safe to call twice."""
        self.stop()
        return self.join(SHUTDOWN_WAIT_S if wait_s is None else wait_s)

    def stop(self) -> None:
        """Every job is cancelled, the queued pool calls are dropped and nothing more is delivered; returns at once."""
        self._closed = True
        self._timer.stop()
        for job in self._all_jobs + [j for _g, j in self._jobs.values()]:
            job.cancel()
        self._jobs.clear()
        self._pending.clear()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def running_work(self) -> tuple[list[threading.Thread], list[Future]]:
        """(the job threads still running, the pool calls not yet ended) — what `join` waits for."""
        self._all_jobs = [j for j in self._all_jobs if j._thread.is_alive()]
        self._calls = [f for f in self._calls if not f.done()]
        return [j._thread for j in self._all_jobs], list(self._calls)

    def join(self, timeout_s: float = SHUTDOWN_WAIT_S) -> list[str]:
        """Wait at most `timeout_s` for this pool's work still running (after `stop`) to end. Returns the names of
        what still runs after it (logged)."""
        threads, calls = self.running_work()
        if not threads and not calls:
            return []
        return wait_threads(threads, calls, timeout_s)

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
