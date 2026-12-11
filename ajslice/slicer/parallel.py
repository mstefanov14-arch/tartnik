"""
ajslice.slicer.parallel — process pool for the per-layer stages (v0.3, P4; ours).

Spawn-safe (Windows, and the Streamlit worker thread on any OS): the pool always uses the "spawn" start
method; every worker entry point is a top-level function of this module; the mesh goes to each worker ONCE,
as plain numpy arrays (`slice.MeshArrays`: vertices, faces, face normals) through the pool initializer —
never a trimesh object; a task is (first plane index, heights) and its result is plain per-plane records
plus shapely polygons (shapely 2 pickles them as WKB: exact doubles, ring order kept).  Classify tasks
carry their own layers (see `classify.classify(..., pool=)`).

Identical to serial, by construction: the per-plane code is the same function (`slice.section_planes`)
on the same arrays, a plane's face subset does not depend on the chunking, and the parent re-assembles the
planes in index order and accumulates every statistic plane by plane in the serial order
(`slice.accumulate_plane_stats`).  Tested on the Eiffel 750 µm run: same polygons, same plan, same .lsp
bytes (`tests/test_progress.py`).

When: a stage starts serially; once it has run `PROBE_S` seconds and its remaining layers are projected to
take ≥ `PARALLEL_MIN_SECONDS` more, the rest of the stage goes to the pool (`LazyPool`: started once per
run, on first need, shared by the slice / classify / SUPPORT stages).  Small jobs therefore never pay the
spawn start-up (≈ 1–2 s per pool here; [ASSUMED] similar or slower on Windows), and the test suite's small
synthetic meshes stay serial whatever `workers` is.

Cancel: the parent checks its `progress.CancelToken` between finished chunks; on cancel it sets the pool's
multiprocessing Event — each worker checks it between planes and returns early — cancels the queued chunks
and re-raises `progress.Cancelled`.  A pool that cannot start or breaks (e.g. a worker killed) is not
fatal: the missing chunks are sliced serially in this process and a note says so.
"""
from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Callable, Optional, Sequence

import numpy as np

from ..assumptions import Assumption, register

log = logging.getLogger(__name__)

MAX_WORKERS_DEFAULT = 4        # workers=None → min(4, cpus − 1) (brief v0.3, P4)
PARALLEL_MIN_LAYERS = 16       # never hand fewer remaining layers than this to the pool
PROBE_S = 2.0                  # [ASSUMED] (ours): a stage runs serially this long before it may go parallel
PARALLEL_MIN_SECONDS = 8.0     # [ASSUMED] (ours): … and only when its remaining serial work is projected ≥ this
MAX_CHUNK = 32                 # layers per task (≤ 1 % of the layers when there are ≥ 100; see chunk_size)
#: after a cancel or an error, how long the pool waits for its workers to stop (each checks the cancel flag between
#: planes) before it ends them; no worker outlives `slice_stl` / `slice_sections` [ASSUMED] (ours)
CLOSE_WAIT_S = 2.0
register(Assumption(
    "CLOSE_WAIT_S", __name__, lambda: CLOSE_WAIT_S, "s",
    "after a cancel or an error, how long the worker processes get to stop before they are ended (no worker is left "
    "running when a slice returns)", "ours, a time limit; process rule: these assumptions seem fine", "", "inner"))

_STATE: dict = {}              # per worker process: {"cancel": Event, "arrays": MeshArrays | None}


def cpu_count() -> int:
    """CPUs this process may use (affinity-aware where the OS says so)."""
    f = getattr(os, "process_cpu_count", None)
    n = f() if f is not None else None
    if not n and hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
        except OSError:
            n = None
    return int(n or os.cpu_count() or 1)


def resolve_workers(workers: Optional[int]) -> int:
    """None → min(4, cpus − 1) (≥ 1); an int ≥ 1 → itself; anything else is a ValueError."""
    if workers is None:
        return max(1, min(MAX_WORKERS_DEFAULT, cpu_count() - 1))
    try:
        w = int(workers)
    except (TypeError, ValueError):
        raise ValueError(f"workers must be a whole number ≥ 1 (got {workers!r})") from None
    if w != workers or w < 1:
        raise ValueError(f"workers must be a whole number ≥ 1 (got {workers!r})")
    return w


# --------------------------------------------------------------------------- #
# worker side (top-level functions: importable by a spawned interpreter)
# --------------------------------------------------------------------------- #
def _init_worker(cancel_event, arrays) -> None:
    _STATE["cancel"] = cancel_event
    _STATE["arrays"] = arrays


def _stopped() -> bool:
    ev = _STATE.get("cancel")
    return bool(ev is not None and ev.is_set())


def _slice_task(start: int, heights: np.ndarray, min_trace_mm: float):
    from .slice import section_planes
    arr = _STATE.get("arrays")
    if arr is None:
        raise RuntimeError("worker has no mesh arrays (pool created without a mesh)")
    return start, section_planes(arr, heights, start, min_trace_mm, "fast", stop=_stopped)


_TASKS = ("ajslice.slicer.classify.classify_chunk", "ajslice.slicer.support.support_chunk")


def _ping() -> int:
    return os.getpid()


def _call_task(fn_name: str, args: tuple):
    """Run one of the known chunk functions (`_TASKS`: classify / SUPPORT chunks) with the cancel flag."""
    import importlib
    if fn_name not in _TASKS:
        raise ValueError(f"unknown worker task {fn_name!r}")
    mod_name, _, fn = fn_name.rpartition(".")
    return getattr(importlib.import_module(mod_name), fn)(*args, stop=_stopped)


# --------------------------------------------------------------------------- #
# parent side
# --------------------------------------------------------------------------- #
class PoolUnavailable(RuntimeError):
    """The process pool could not start or broke; the caller continues serially."""


class _MainHidden:
    """While the workers are spawned, hide `__main__`'s file / spec so the children do not re-import the
    caller's script.  Workers only run functions of this package, so they never need `__main__`; without
    this a user script that lacks the ``if __name__ == "__main__":`` guard would run itself again in every
    worker (spawn re-imports the main module — the classic Windows multiprocessing pitfall)."""

    def __enter__(self):
        import sys
        self.main = sys.modules.get("__main__")
        self.saved = {}
        if self.main is not None:
            for k in ("__file__", "__spec__"):
                if k in self.main.__dict__:
                    self.saved[k] = self.main.__dict__[k]
            self.main.__dict__.pop("__file__", None)
            self.main.__dict__["__spec__"] = None
        return self

    def __exit__(self, *exc):
        if self.main is not None:
            self.main.__dict__.pop("__spec__", None)
            self.main.__dict__.update(self.saved)


def _end_workers(mgr, procs: list, wait_s: float) -> None:
    """Wait up to `wait_s` for the executor's manager thread (it sends the workers their stop sentinel and joins
    them), then terminate and, a second later, kill the workers still alive; each worker is joined."""
    import time
    t_end = time.monotonic() + max(0.0, float(wait_s))
    if mgr is not None:
        mgr.join(max(0.0, t_end - time.monotonic()))
    for p in procs:
        p.join(max(0.0, t_end - time.monotonic()))
    for end in ("terminate", "kill"):
        alive = [p for p in procs if p.is_alive()]
        if not alive:
            break
        log.warning("worker pool: %d worker process(es) still running %.0f s after the stop — %s",
                    len(alive), wait_s, "ending them" if end == "terminate" else "killing them")
        for p in alive:
            try:
                getattr(p, end)()
            except Exception:                          # pragma: no cover - already gone
                log.debug("worker %s failed (already gone)", end, exc_info=True)
        for p in alive:
            p.join(1.0)


class WorkerPool:
    """A spawn-context process pool for one pipeline run (shared by the slice / classify / support stages).

    `arrays` (a `slice.MeshArrays`) is sent once to every worker at start-up; `parallel_sections` needs it.
    Use as a context manager, or call `close()`."""

    def __init__(self, workers: int, arrays=None) -> None:
        self.workers = int(workers)
        self.arrays = arrays
        self.notes: list[str] = []
        ctx = mp.get_context("spawn")
        self.cancel_event = ctx.Event()
        try:
            with _MainHidden():
                self.ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx, initializer=_init_worker,
                                              initargs=(self.cancel_event, arrays))
                # spawn starts every worker at the first submit: do it now, while __main__ is hidden, and wait
                # until each one has imported the package (start-up is then measured, not hidden in stage 1)
                pings = [self.ex.submit(_ping) for _ in range(self.workers)]
            for f in pings:
                f.result(timeout=300)
        except Exception as exc:                       # pragma: no cover - platform specific
            try:
                self.ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                log.debug("worker pool shutdown after init failure failed", exc_info=True)
            raise PoolUnavailable(f"process pool could not start ({exc.__class__.__name__}: {exc})") from exc
        self.broken = False

    def cancel(self) -> None:
        self.cancel_event.set()

    def close(self, wait: bool = True) -> None:
        """Shut the pool down. ``wait=True``: after the queued work, the workers are joined. ``wait=False`` (after a
        cancel or an error): the queued chunks are dropped, the cancel flag is set (a worker stops between planes),
        and the workers are waited for at most CLOSE_WAIT_S, then ended (terminate, then kill, one second each) —
        so no worker of this pool is alive when close returns, at most CLOSE_WAIT_S + 2 s later. Workers write no
        file, so ending one loses nothing."""
        mgr = getattr(self.ex, "_executor_manager_thread", None)
        procs = list((getattr(self.ex, "_processes", None) or {}).values())
        if not wait:
            self.cancel_event.set()
        try:
            self.ex.shutdown(wait=wait, cancel_futures=True)
        except Exception:                              # pragma: no cover
            log.debug("worker pool shutdown failed", exc_info=True)
        if not wait:
            _end_workers(mgr, procs, CLOSE_WAIT_S)

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close(wait=exc[0] is None)

    def run(self, tasks: Sequence[tuple], fn, on_result: Callable[[int, object], None]) -> dict[int, object]:
        """Submit `fn(*task)` for every task; call `on_result(task_index, result)` as each finishes (it may
        raise — e.g. `progress.Cancelled` — which cancels the rest and propagates).  Returns
        {task_index: result} for the tasks that finished; a broken pool stops early (`self.broken`) and the
        caller does the missing tasks itself."""
        done: dict[int, object] = {}
        if self.broken:
            return done
        try:
            futs = {self.ex.submit(fn, *t): i for i, t in enumerate(tasks)}
        except Exception as exc:
            self._mark_broken(exc)
            return done
        pending = set(futs)
        try:
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in sorted(finished, key=lambda f: futs[f]):
                    i = futs[f]
                    try:
                        r = f.result()
                    except Exception as exc:           # BrokenProcessPool, pickling, a worker error
                        self._mark_broken(exc)
                        for g in pending:
                            g.cancel()
                        return done
                    done[i] = r
                    on_result(i, r)
        except BaseException:
            self.cancel()
            for g in pending:
                g.cancel()
            raise
        return done

    def _mark_broken(self, exc: BaseException) -> None:
        self.broken = True
        msg = (f"parallel run stopped ({exc.__class__.__name__}: {exc}); the remaining layers were done "
               "serially in this process — the result is the same, only slower")
        if msg not in self.notes:
            self.notes.append(msg)
        log.warning(msg)


class LazyPool:
    """One `WorkerPool` per pipeline run, started on first `get()` (None when workers < 2, or when it could
    not start / broke — the caller then stays serial).  `notes` collects what the user should be told."""

    def __init__(self, workers: int, arrays=None) -> None:
        self.workers = int(workers)
        self.arrays = arrays
        self.pool: Optional[WorkerPool] = None
        self.failed = False
        self.notes: list[str] = []
        self.used_by: list[str] = []          # stages that went parallel (report / tests)
        self.t_start: Optional[float] = None  # pool start-up seconds (first get)

    @property
    def broken(self) -> bool:
        return self.failed or (self.pool is not None and self.pool.broken)

    def get(self) -> Optional[WorkerPool]:
        if self.workers < 2 or self.failed:
            return None
        if self.pool is None:
            import time
            t0 = time.perf_counter()
            try:
                self.pool = WorkerPool(self.workers, arrays=self.arrays)
            except PoolUnavailable as exc:
                self.failed = True
                self.notes.append(f"{exc}; ran serially")
                log.warning("%s; running serially", exc)
                return None
            self.t_start = time.perf_counter() - t0
        if self.pool.broken:
            for n in self.pool.notes:
                if n not in self.notes:
                    self.notes.append(n)
            return None
        return self.pool

    def cancel(self) -> None:
        if self.pool is not None:
            self.pool.cancel()

    def close(self, wait: bool = True) -> None:
        if self.pool is not None:
            for n in self.pool.notes:
                if n not in self.notes:
                    self.notes.append(n)
            self.pool.close(wait=wait)


def should_go_parallel(lazy: Optional[LazyPool], done: int, total: int, elapsed_s: float) -> bool:
    """True when a serial stage should hand its remaining layers to the pool (see the module docstring)."""
    if lazy is None or lazy.workers < 2 or lazy.broken or done <= 0:
        return False
    left = total - done
    if left < max(PARALLEL_MIN_LAYERS, 2 * lazy.workers) or elapsed_s < PROBE_S:
        return False
    return left * elapsed_s / done >= PARALLEL_MIN_SECONDS


TARGET_EVENT_S = 1.0           # aim for about one finished chunk (= one progress event) per second


def chunk_size(n: int, workers: int, cap: int = MAX_CHUNK, s_per_layer: Optional[float] = None) -> int:
    """Layers per task: ≤ cap, ≤ 1 % of the layers (progress granularity), ≥ 4 tasks per worker and — when the
    serial probe measured `s_per_layer` — about `workers` × TARGET_EVENT_S seconds of work, so that with
    `workers` chunks in flight one finishes about once a second (v0.3: count-only chunks of heavy layers left
    33 s between events on the 4.54 mm test plate under load)."""
    c = min(cap, max(1, n // 100), max(1, math.ceil(n / (4 * max(1, workers)))))
    if s_per_layer is not None and s_per_layer > 0:
        c = min(c, max(1, int(max(1, workers) * TARGET_EVENT_S / s_per_layer)))
    return max(1, c)


def parallel_sections(arr, heights: np.ndarray, min_trace_mm: float, pool: WorkerPool, *, start: int = 0,
                      on_chunk=None, s_per_layer: Optional[float] = None) -> list[tuple]:
    """`slice.section_planes` for `heights` (global plane indices start, start+1, …), chunked across the
    pool's workers.  Returns the per-plane ``(kept, dropped, record)`` list in plane order (identical to the
    serial call); planes a broken pool did not do are done here.  ``on_chunk(n_done, last_index,
    polygons_of_last_plane)`` after every finished chunk (may raise to cancel)."""
    from .slice import section_planes
    n = len(heights)
    if pool.arrays is not arr:
        raise ValueError("the worker pool was started for a different mesh")
    out: list = [None] * n
    c = chunk_size(n, pool.workers, s_per_layer=s_per_layer)
    tasks = [(start + s0, heights[s0:s0 + c], float(min_trace_mm)) for s0 in range(0, n, c)]
    counter = [0]

    def got(i: int, r) -> None:
        g0, planes = r
        if len(planes) < len(tasks[i][1]):             # a worker stopped early: only after a cancel
            from ..progress import Cancelled
            raise Cancelled("slicing cancelled by the user")
        for j, pl in enumerate(planes):
            out[g0 - start + j] = pl
        counter[0] += len(planes)
        if on_chunk is not None:
            on_chunk(counter[0], g0 + len(planes) - 1, planes[-1][0])

    pool.run(tasks, _slice_task, got)
    for i in range(n):                                 # a broken pool: finish here, in order
        if out[i] is None:
            out[i] = section_planes(arr, heights[i:i + 1], start + i, min_trace_mm, "fast")[0]
            counter[0] += 1
            if on_chunk is not None:
                on_chunk(counter[0], start + i, out[i][0])
    return out


def run_adaptive(n: int, serial_one: Callable[[int], object], make_task: Callable[[int, int], tuple],
                 lazy: Optional[LazyPool], stage: str, on_done: Optional[Callable[[int, int], None]] = None
                 ) -> list:
    """Per-item results for items 0..n−1 in order (the per-layer passes of classify and SUPPORT).

    Items run serially (`serial_one(i)`) until `should_go_parallel`; the remaining items then go to the pool
    in chunks — `make_task(i0, i1)` → ``(dotted top-level function name, args)``; the function gets
    ``stop=`` and returns one result per item of [i0, i1).  A broken pool's missing items are done serially
    here.  ``on_done(n_done, i_last)`` after every serial item / finished chunk (may raise to cancel)."""
    import time
    results: list = [None] * n
    t0 = time.perf_counter()
    done = 0
    i = 0
    while i < n:
        results[i] = serial_one(i)
        done += 1
        if on_done is not None:
            on_done(done, i)
        i += 1
        if i < n and should_go_parallel(lazy, done, n, time.perf_counter() - t0):
            wp = lazy.get()
            if wp is None:
                continue
            lazy.used_by.append(stage)
            c = chunk_size(n - i, wp.workers, s_per_layer=(time.perf_counter() - t0) / done)
            bounds = [(a, min(a + c, n)) for a in range(i, n, c)]
            tasks = [make_task(a, b) for a, b in bounds]
            counter = [done]

            def got(ti: int, r) -> None:
                a, b = bounds[ti]
                if len(r) < b - a:                     # a worker stopped early: only after a cancel
                    from ..progress import Cancelled
                    raise Cancelled("slicing cancelled by the user")
                results[a:b] = r
                counter[0] += len(r)
                if on_done is not None:
                    on_done(counter[0], b - 1)

            wp.run(tasks, _call_task, got)
            done = counter[0]
            for j in range(i, n):                      # a broken pool: finish here, in order
                if results[j] is None:
                    results[j] = serial_one(j)
                    done += 1
                    if on_done is not None:
                        on_done(done, j)
            break
    return results
