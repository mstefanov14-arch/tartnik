"""
ajslice.optimize.worker — "Optimize for AJ…" in its own process (v1.1 Phase 3; docs/PLAN_v1.1.md D3).

One worker process per optimize run, started with the **spawn** context on every OS (so a Linux test behaves like the
Windows app).  The worker calls `candidates.optimize(...)` with the arguments the sheet passes, then does the sheet's
own post-processing that needs the geometry (the FAIL count of each candidate's own slice and, when no candidate
reaches 0 FAIL, the diagnosis of the original at the envelope).  Progress and log lines come back over a queue; the
result comes back as the optimizer's own objects (`Candidates` of `contracts.Candidate`), pickled in the worker and
read in a reader thread of the app — never on the GUI thread.

* **Cancel** ends the process at once: terminate, then kill after `CANCEL_GRACE_S` (2 s).  Nothing half-finished is
  delivered.
* **A crash or a memory death** of the worker (an exception, `os._exit`, the OS killing it) never reaches the app:
  the job ends "crashed" with the exit code and the worker's last log lines.
* **What comes back** is the optimizer's own `Candidates` list, pickled whole: its candidates (each with its slice
  result, its stack and its per-body mesh — `mesh.metadata["bodies"]` too) and, for an empty result, `why`,
  `reasons`, `suggestions` and `notes` (v1.1 A3) — the sheet reads them exactly as from an in-process run.
  A geometry that carries a precision grid travels with it (`dumps_result`; WKB alone drops it, and the app's slice of
  such a design then differs: a blind test's held_and_hooked Jointed plan at 300-NMC / 225, paths 1352 → 1384, ours).
* **The v1.0 watchdog** (`candidates.CHAIN_BUDGET_S` / `MEM_BUDGET_MB` per chain) runs inside the worker, unchanged —
  it now measures the worker's own memory.
* The worker watches the app: if the app process disappears, the worker exits (no orphan after an app crash).
* **The original's diagnosis** (`candidates._DIAG_CACHE`, reused for the other intent) is carried from one worker to
  the next by the app, so a second run on the same design does not diagnose it again.
* **Windows** (`ajslice.exe` = `pythonw.exe -m ajslice.gui`): the child runs the same interpreter; when the app runs
  windowless (pythonw) the child is pythonw too, so no console window opens.  The child imports only this module, the
  optimizer and what the payload needs — never Qt; `ajslice/gui/__main__.py` keeps its `__main__` guard and calls
  `multiprocessing.freeze_support()`.
* **In-process fallback** — only when a process cannot be used: the spawn failed, or `candidates.optimize` /
  `diagnose` were replaced in this process (a test stub, a monkeypatch: a new interpreter could not run them).  The
  job then says why in `note` (one line in the sheet).

Qt-free.  Timing values are wall-clock measurements of this run (ours).
"""
from __future__ import annotations

import importlib
import logging
import os
import pickle
import queue as _queue
import sys
import threading
import time
import traceback
from collections import deque
from typing import Any, Callable, Optional

log = logging.getLogger("ajslice.optimize.worker")

MODULE = "ajslice.optimize.candidates"
START_METHOD = "spawn"
#: terminate, then kill after this many seconds (PLAN_v1.1 D3)
CANCEL_GRACE_S = 2.0
#: at most one progress message per this many seconds (a stage change or the end always goes)
PROGRESS_EVERY_S = 0.05
#: log lines kept per job / shown with a crash
MAX_LOG_LINES = 400
LOG_TAIL = 8
#: after the worker exited without a result, wait this long for its last queued messages
DRAIN_S = 1.0
#: the parent-alive watch in the worker (seconds)
PARENT_WATCH_S = 1.0

CRASH_TEXT = ("The optimizer stopped unexpectedly (exit code {code}) — the app is fine; try a smaller size or the "
              "other intent.")


def _regrid(rebuild: Callable, args: tuple, tree: Any) -> Any:
    """A geometry of the worker's result read back in the app, with the precision grids it carried in the worker put
    back (`candidates._with_grid`; coordinates untouched)."""
    from .candidates import _with_grid
    return _with_grid(rebuild(*args), tree)


class _GridPickler(pickle.Pickler):
    """The result's pickler: a geometry that carries a precision grid (`candidates._grid_tree` — a part put on
    `pins.SNAP_MM`'s grid keeps it, and the app's slice of the design snaps to it) travels with its grids, which
    shapely's own pickling (WKB) drops; every other object pickles as before (the same bytes)."""

    def __init__(self, *a, **kw) -> None:
        import shapely
        from .candidates import _grid_tree
        super().__init__(*a, **kw)
        self._geom, self._tree = shapely.Geometry, _grid_tree

    def reducer_override(self, obj):
        if isinstance(obj, self._geom):
            tree = self._tree(obj)
            if tree is not None:
                rebuild, args = obj.__reduce__()[:2]
                return _regrid, (rebuild, args, tree)
        return NotImplemented


def dumps_result(out: Any) -> bytes:
    """The worker's result as the bytes it sends the app (`pickle.loads` reads them), its geometries' grids kept."""
    import io
    buf = io.BytesIO()
    _GridPickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(out)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# what the sheet's post-processing needs (Qt-free; gui/optimizer.py delegates to these)
# --------------------------------------------------------------------------- #
def fail_layers_of(c: Any) -> Optional[int]:
    """FAIL layers in the candidate's OWN slice: `Candidate.metrics.fail_layers`, else counted from its result; None
    ("not counted") when there is neither or the count raised — never 0, which would show the design as printable.
    Every reader says "not counted" for None and never ranks or shows such a design as printing."""
    m = getattr(c, "metrics", None)
    if m is not None and getattr(m, "fail_layers", None) is not None:
        return int(m.fail_layers or 0)
    res = getattr(c, "result", None)
    if res is None:
        return None
    try:
        from ..services import helpers as H
        return int(H.status_counts(H.layer_status_for(res)["statuses"]).get("fail", 0))
    except Exception:
        log.warning("the FAIL layers of a design could not be counted", exc_info=True)
        return None


def envelope_reasons(C: Any, source: Any, profile: Any, prm: dict):
    """`candidates.diagnose` of the original scaled to the envelope (stack_from_mesh → slice_sections), or None when
    that cannot be read (a build without them, an error) — the sheet then says the slice's own size."""
    try:
        from ..pipeline import slice_sections
        from .stack import stack_from_mesh
        mesh = getattr(source, "mesh", source)
        if prm.get("box_mm") is not None:              # v1.3: the Size step's box
            st = stack_from_mesh(mesh, profile, box_mm=prm["box_mm"], separate_z=bool(prm.get("separate_z")))
        else:
            st = stack_from_mesh(mesh, profile, target_height_mm=prm["target_height_mm"],
                                 max_width_mm=prm["max_width_mm"])
        return list(C.diagnose(slice_sections(st, profile, **dict(prm.get("slice_options") or {}))).reasons)
    except Exception:
        log.info("optimizer: the envelope's diagnosis could not be read", exc_info=True)
        return None


def run_task(C: Any, source: Any, profile: Any, prm: dict, name: Optional[str], *,
             progress: Optional[Callable] = None, cancel: Any = None, on_design: Optional[Callable] = None) -> dict:
    """One optimize run as the sheet needs it: {"raw": the optimizer's list (Candidates), "fail_layers": [int per
    candidate], "env_reasons": the original's diagnosis at the envelope when no candidate reaches 0 FAIL (else None)}.
    The same function runs in the worker and in the in-process fallback."""
    import inspect
    kw = dict(intent=prm["intent"], target_height_mm=prm.get("target_height_mm"), max_width_mm=prm.get("max_width_mm"),
              allow_removal=prm["allow_removal"], progress=progress, cancel=cancel)
    try:
        params = inspect.signature(C.optimize).parameters
    except (TypeError, ValueError):
        params = {}
    if name and "name" in params:
        kw["name"] = name                      # files and the AutoCAD command read <model>_opt1
    # v1.1 fix round (F2): "Run it without the time limit" — `chain_budget_s` (None = no time limit; the
    # memory budget still holds), passed only when the sheet asks for it and this build's optimize() takes it
    if "chain_budget_s" in prm and accepts_chain_budget(C):
        kw["chain_budget_s"] = prm["chain_budget_s"]
    # v1.1 (after F1): the other intent's outcome for the same design and profile — each run is its own process, so
    # the optimizer cannot remember it; with it, a suggestion never names an intent that already gave nothing
    if prm.get("other_outcome") and "other_outcome" in params:
        kw["other_outcome"] = dict(prm["other_outcome"])
    # v1.3 (items 6, 8): the Size step's box, the settings column's slice options and a Find-a-size probe — passed
    # when the sheet sets them and this build's optimize() names them (a wrapper's **kw is not enough: it may hand
    # them to an optimize() that does not take them)
    for k in ("box_mm", "separate_z", "slice_options", "probe"):
        if prm.get(k) not in (None, False, {}) and k in params:
            kw[k] = prm[k]
    if kw.get("box_mm") is not None:
        kw.pop("target_height_mm", None)
        kw.pop("max_width_mm", None)
    if prm.get("infill") and "infill" in params:      # v1.3: Lattice infill from the Optimize settings
        kw["infill"] = dict(prm["infill"])
    if prm.get("allow_loss") is False and "allow_loss" in params:   # 1.9 (D1f): on unless the sheet turns it off
        kw["allow_loss"] = False
    # how the limits are measured ("time" | "work") and the hand-over of each design as it is scored
    if prm.get("budget") not in (None, "time") and "budget" in params:
        kw["budget"] = prm["budget"]
    if on_design is not None and "on_design" in params:
        kw["on_design"] = on_design
    t0 = time.perf_counter()
    raw = C.optimize(source, profile, **kw)
    raw = raw if raw is not None else []
    if prm.get("probe"):                               # v1.3: one height of Find a size — a slim answer
        return probe_result(raw, prm, seconds=time.perf_counter() - t0)
    fl = [fail_layers_of(c) for c in list(raw)]
    env = None
    if not any(n == 0 for n in fl) and not getattr(raw, "stopped_early", False):   # (a stopped run: no more work)
        # v1.1 0-FAIL gate: nothing to show — say why at the envelope
        env = envelope_reasons(C, source, profile, prm)
    return {"raw": raw, "fail_layers": fl, "env_reasons": env}


def probe_result(raw: Any, prm: dict, *, seconds: Optional[float] = None) -> dict:
    """v1.3: what a Find-a-size probe sends back — {"probe": the table row (`find_size.probe_row`),
    "closest": the closest attempt (its stack and metrics; no slice result, no mesh: the sheet meshes the one it
    shows), "raw": None} — so a printable height costs a few bytes and a failing one its design only."""
    from .find_size import probe_row
    h = float(prm.get("probe_height_um") or 0.0)
    row = probe_row(h, raw, seconds=seconds)
    cl = getattr(raw, "closest", None)
    if cl is not None:
        import copy
        cl = copy.copy(cl)
        cl.result = None                               # (the slice result is the bulk; its failing layers are in meta)
        cl.mesh = cl.heat = None
    return {"raw": None, "probe": row, "closest": cl, "fail_layers": [], "env_reasons": None}


def accepts_chain_budget(C: Any = None) -> bool:
    """`candidates.optimize` takes ``chain_budget_s`` keyword in this build (v1.1 fix round, F2: until F1
    is merged the "Run it without the time limit" button stays hidden)."""
    import inspect
    try:
        if C is None:
            C = importlib.import_module(MODULE)
        p = inspect.signature(C.optimize).parameters
    except Exception:
        return False
    return "chain_budget_s" in p


# --------------------------------------------------------------------------- #
# can a new interpreter run it?
# --------------------------------------------------------------------------- #
def resolve_target(module: str = MODULE) -> tuple[Optional[str], str]:
    """(the module a worker imports to run `optimize` / `diagnose`, "") — or (None, why) when they cannot run in a new
    interpreter: replaced in this process (a monkeypatch, a lambda, a test stub's spy) or from different modules."""
    try:
        C = sys.modules.get(module) or importlib.import_module(module)
    except Exception as exc:
        return None, f"the optimizer could not be imported ({exc.__class__.__name__}: {exc})"
    mods = set()
    for attr in ("optimize", "diagnose"):
        fn = getattr(C, attr, None)
        if fn is None:
            if attr == "optimize":
                return None, "the optimizer has no optimize()"
            continue
        m, q = getattr(fn, "__module__", None), str(getattr(fn, "__qualname__", "") or "")
        if not m or m in ("__main__", "__mp_main__") or "<" in q:
            return None, f"{attr}() was replaced in this process ({q or fn!r})"
        try:
            obj: Any = importlib.import_module(m)
            for part in q.split("."):
                obj = getattr(obj, part)
        except Exception:
            return None, f"{attr}() is not importable as {m}.{q}"
        if obj is not fn:
            return None, f"{attr}() was replaced in this process ({m}.{q})"
        mods.add(m)
    if len(mods) != 1:
        return None, "optimize() and diagnose() come from different modules (replaced in this process)"
    return mods.pop(), ""


def child_executable() -> Optional[str]:
    """The interpreter for the worker: the app's own; on Windows, pythonw.exe when the app has no console (so the
    child never opens a console window).  None = multiprocessing's default (sys.executable)."""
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
    """The spawn context (explicitly, on every OS) with the right executable."""
    import multiprocessing as mp
    ctx = mp.get_context(START_METHOD)
    exe = child_executable()
    if exe:
        ctx.set_executable(exe)
    return ctx


# --------------------------------------------------------------------------- #
# the child
# --------------------------------------------------------------------------- #
def _peak_rss_mb() -> float:
    """The worker's peak resident memory (MB): ru_maxrss (Linux KiB / macOS bytes), PeakWorkingSetSize (Windows)."""
    try:
        import resource
        r = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return r / 2 ** 20 if sys.platform == "darwin" else r / 1024.0
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / 2 ** 20
    except Exception:
        pass
    return 0.0


class _QueueLog(logging.Handler):
    """The worker's log records → the app (one line each)."""

    def __init__(self, q) -> None:
        super().__init__(logging.INFO)
        self.q = q
        self.setFormatter(logging.Formatter("%(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.q.put(("log", time.time(), record.levelname, self.format(record)))
        except Exception:
            pass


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
        if not alive:                                   # the app is gone: nobody reads the result — stop now
            os._exit(3)


def _child_main(q, payload: dict) -> None:
    """The worker process's entry (spawned): run the task, send the result (pickled here), exit."""
    t0 = time.monotonic()
    for s in ("stdout", "stderr"):                     # pythonw: no streams — a print must never fail
        if getattr(sys, s) is None:
            setattr(sys, s, open(os.devnull, "w", encoding="utf-8"))
    threading.Thread(target=_watch_parent, name="ajslice-worker-parent-watch", daemon=True).start()
    root = logging.getLogger()
    for h in list(root.handlers):                      # the app's file handler is the app's: never two writers
        root.removeHandler(h)
    root.addHandler(_QueueLog(q))
    root.setLevel(logging.INFO)
    logging.getLogger("ajslice").setLevel(logging.INFO)
    q.put(("hello", os.getpid(), time.monotonic() - t0))
    try:
        hook = payload.get("test_hook") or ""
        if hook in ("raise", "exit9", "hang", "unchecked-hang"):   # tests only: crash / raise / hang on purpose
            _test_hook(hook, q)
        C = importlib.import_module(payload["module"])
        cache = getattr(C, "_DIAG_CACHE", None)
        if isinstance(cache, dict) and payload.get("diag_cache"):
            cache.update(payload["diag_cache"])
        q.put(("ready", time.monotonic() - t0))
        last = {"t": 0.0, "stage": None}

        def progress(ev=None, *args, **kw) -> None:
            stage = str(getattr(ev, "stage", "") or (ev.get("stage", "") if isinstance(ev, dict) else ""))
            msg = str(getattr(ev, "message", "") or (ev.get("message", "") if isinstance(ev, dict) else ""))
            frac = getattr(ev, "fraction", None) if not isinstance(ev, dict) else ev.get("fraction")
            if isinstance(ev, str):
                stage, msg = ev, (str(args[1]) if len(args) > 1 else ev)
                frac = args[0] if args else None
            now = time.monotonic()
            if stage != last["stage"] or now - last["t"] >= PROGRESS_EVERY_S or (frac is not None and frac >= 1.0):
                last.update(t=now, stage=stage)
                q.put(("progress", stage, msg, None if frac is None else float(frac)))
        if hook == "empty" and hasattr(C, "Candidates"):   # tests only: an empty result with its explanation
            raw = C.Candidates([], notes=["test: a chain stopped (on purpose)"],
                               why="test: no redesign prints at this size. What could work: a larger size.",
                               suggestions=["a larger size"])
            out = {"raw": raw, "fail_layers": [], "env_reasons": None}
        else:
            out = run_task(C, payload["source"], payload["profile"], payload["params"], payload.get("name"),
                           progress=progress, cancel=None, on_design=_Scored(q, hook))
        cache = getattr(C, "_DIAG_CACHE", None)
        out["diag_cache"] = dict(cache) if isinstance(cache, dict) else None
        out["peak_rss_mb"] = _peak_rss_mb()
        out["worker_s"] = time.monotonic() - t0
        blob = dumps_result(out)
        q.put(("result", blob))
    except BaseException as exc:                       # noqa: BLE001 — reported to the app, then exit code 1
        q.put(("error", f"{exc.__class__.__name__}: {exc}", traceback.format_exc(limit=12)))
        q.close()
        q.join_thread()
        sys.exit(1)
    q.close()
    q.join_thread()


class _Scored:
    """The worker's hand-over: each design as it is scored → the app keeps it; the run's sentence when the model's
    holes, bores and rooms could not be found → the app keeps it too, at once (a cancel ends the process, so it could
    not be sent after)."""

    def __init__(self, q, hook: str = "") -> None:
        self.q, self.hook = q, hook

    def __call__(self, cand, info) -> None:
        self.q.put(("scored", dumps_result({"cand": cand, "info": dict(info)})))
        if self.hook == "hold-after-scored":           # tests only: wait here for the app's cancel (no race with
            while True:                                # the run's own end)
                time.sleep(0.05)

    def elements_unchecked(self, text: str) -> None:
        self.q.put(("elements_unchecked", str(text)))


def _test_hook(hook: str, q) -> None:
    """Tests only (never set by the app): make the worker fail the way a real one could."""
    if hook == "unchecked-hang":                       # the run's elements sentence, then a run that goes on
        _Scored(q).elements_unchecked("test: the model's holes, bores and rooms could not be found (on purpose).")
        hook = "hang"
    if hook == "raise":
        raise RuntimeError("test: the worker raised on purpose")
    if hook == "exit9":
        q.put(("log", time.time(), "INFO", "ajslice.optimize.worker: test: exiting with code 9 on purpose"))
        q.close()
        q.join_thread()
        os._exit(9)
    if hook == "hang":
        q.put(("progress", "operators", "test: hanging on purpose", 0.1))
        while True:
            time.sleep(0.05)


# --------------------------------------------------------------------------- #
# the job (what the sheet polls; the same surface as services.jobs.SliceJob)
# --------------------------------------------------------------------------- #
class WorkerJob:
    """One optimize run in a spawned worker.  `status`: running → done | cancelled | crashed.  `result` (done): the
    `run_task` dict.  `snapshot()` is what the sheet's progress line draws.  Thread-safe."""

    in_process = False

    def __init__(self, payload: dict, *, label: str = "optimize", ctx=None) -> None:
        self.label = label
        self.status = "running"
        self.result: Any = None
        self.error: Optional[str] = None
        self.exitcode: Optional[int] = None
        self.note = ""
        self.t0 = time.monotonic()
        self.t_end: Optional[float] = None
        self.started_s: Optional[float] = None         # the worker said hello (interpreter + payload up)
        self.ready_s: Optional[float] = None           # the optimizer imported in the worker
        self.cancel_s: Optional[float] = None          # cancel → the process gone
        self.result_bytes = 0
        self.traceback = ""                            # the worker's traceback when it raised
        self.worker_error = ""                         # its exception line
        self.stage, self.message, self.fraction = "load", "starting the optimizer process", None
        self.n_events = 0
        self.log: deque = deque(maxlen=MAX_LOG_LINES)
        self.pid: Optional[int] = None
        #: the designs the worker sent as it scored them (pickled) and, after a cancel, what they make
        #: (`early_result`: the run_task dict of a stopped-early result) — None when nothing was scored
        self._scored: list = []
        self.early: Optional[dict] = None
        #: the run's sentence when the model's holes, bores and rooms could not be found (sent by the worker as soon
        #: as it is known), "" otherwise — what a cancel says, as the command line's stop does
        self.elements_unchecked = ""
        self._module = payload.get("module") or MODULE
        self._profile = payload.get("profile")
        self._lock = threading.Lock()
        self._cancel_req: Optional[float] = None
        self._done = threading.Event()
        ctx = ctx or get_context()
        self._q = ctx.Queue()
        self.proc = ctx.Process(target=_child_main, args=(self._q, payload), name="ajslice-optimizer", daemon=True)
        self.proc.start()                               # may raise: the caller falls back in-process
        self.pid = self.proc.pid
        self._reader = threading.Thread(target=self._read, name="ajslice-optimizer-reader", daemon=True)
        self._reader.start()

    # ------------------------------------------------------------------ state
    @property
    def running(self) -> bool:
        return self.status in ("running", "cancelling")

    @property
    def cancelling(self) -> bool:
        return self.status == "cancelling"

    def elapsed_s(self) -> float:
        return (self.t_end if self.t_end is not None else time.monotonic()) - self.t0

    def log_tail(self, n: int = LOG_TAIL) -> list[str]:
        with self._lock:
            return [ln for ln in list(self.log)[-n:]]

    def snapshot(self) -> dict:
        with self._lock:
            return dict(label=self.label, status=self.status, stage=self.stage, message=self.message,
                        fraction=self.fraction, elapsed_s=self.elapsed_s(), cancelling=self.status == "cancelling",
                        n_events=self.n_events, log=list(self.log)[-15:], error=self.error, exitcode=self.exitcode,
                        pid=self.pid, in_process=False)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the job is final (tests / the CLI); True when it is."""
        return self._done.wait(timeout)

    # ------------------------------------------------------------------ cancel
    def cancel(self) -> bool:
        """End the worker at once: terminate, kill after CANCEL_GRACE_S.  Returns immediately (a helper thread does
        the waiting); True when it was running."""
        with self._lock:
            if self.status != "running":
                return False
            self.status = "cancelling"
            self._cancel_req = time.monotonic()
            self.message = "cancelling — ending the optimizer process"
        threading.Thread(target=self._stop, name="ajslice-optimizer-stop", daemon=True).start()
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
            log.exception("stopping the optimizer process")
        try:                                           # the designs scored before the cancel are offered
            self.early = early_result(self._module, self._scored, self._profile)
        except Exception:
            log.exception("the designs scored before the cancel")
            self.early = None
        self._finish("cancelled")

    # ------------------------------------------------------------------ the reader thread
    def _read(self) -> None:
        q, p = self._q, self.proc
        gone_at: Optional[float] = None
        while not self._done.is_set():
            try:
                msg = q.get(timeout=0.1)
            except _queue.Empty:
                msg = None
            except (EOFError, OSError, ValueError):     # the pipe / the queue closed (the job is final)
                if self._done.is_set():
                    return
                msg = None
                time.sleep(0.05)
            except Exception:                           # a message that cannot be read
                if self._done.is_set():
                    return
                log.exception("optimizer worker message")
                msg = None
            if msg is not None:
                if self._take(msg):
                    return
                continue
            if self.status == "cancelling":
                continue                               # _stop finishes the job
            if not p.is_alive():
                gone_at = gone_at or time.monotonic()
                if time.monotonic() - gone_at >= DRAIN_S:
                    self.exitcode = p.exitcode
                    with self._lock:
                        if self.error is None:
                            self.error = CRASH_TEXT.format(code=self.exitcode)
                    self._finish("crashed")
                    return

    def _take(self, msg: tuple) -> bool:
        """One message from the worker; True when the job is final."""
        kind = msg[0]
        if kind == "hello":
            with self._lock:
                self.pid, self.started_s = int(msg[1]), self.elapsed_s()
                self.message = "the optimizer process started"
            return False
        if kind == "ready":
            with self._lock:
                self.ready_s = self.elapsed_s()
            return False
        if kind == "progress":
            with self._lock:
                if self.status == "running":
                    self.stage, self.message = msg[1] or self.stage, msg[2] or msg[1] or self.message
                    if msg[3] is not None:
                        self.fraction = max(0.0, min(1.0, float(msg[3])))
                self.n_events += 1
            return False
        if kind == "log":
            with self._lock:
                self.log.append(f"+{self.elapsed_s():7.1f} s  {msg[3]}")
            return False
        if kind == "scored":                           # kept until the run ends (read only after a cancel)
            with self._lock:
                self._scored.append(msg[1])
            return False
        if kind == "elements_unchecked":               # the run's sentence, kept for a cancel
            with self._lock:
                self.elements_unchecked = str(msg[1])
            return False
        if kind == "error":
            with self._lock:
                self.log.append(f"+{self.elapsed_s():7.1f} s  {msg[1]}")
                tb = [ln for ln in str(msg[2]).strip().splitlines() if ln.strip()]
                self.traceback = "\n".join(tb)
            self.proc.join(5.0)
            self.exitcode = self.proc.exitcode if self.proc.exitcode is not None else 1
            with self._lock:
                self.error = CRASH_TEXT.format(code=self.exitcode)
                self.worker_error = str(msg[1])
            self._finish("crashed")
            return True
        if kind == "result":
            blob = msg[1]
            try:
                out = pickle.loads(blob)
            except Exception as exc:
                with self._lock:
                    self.error = f"The optimizer's result could not be read ({exc.__class__.__name__}: {exc})."
                self._finish("crashed")
                return True
            self.result_bytes = len(blob)
            self.proc.join(10.0)
            self.exitcode = self.proc.exitcode
            with self._lock:
                self.result = out
                self.fraction, self.stage = 1.0, "done"
            self._finish("done")
            return True
        return False

    def _finish(self, status: str) -> None:
        with self._lock:
            if self._done.is_set():
                return
            if self.status == "cancelling" and status != "cancelled":
                status = "cancelled"                    # a result that raced the cancel is never delivered
                self.result = None
            self.t_end = time.monotonic()
            if status == "cancelled" and self._cancel_req is not None:
                self.cancel_s = self.t_end - self._cancel_req
                self.result = None
            self.status = status
            self._done.set()
        try:
            self._q.close()
            self._q.cancel_join_thread()
        except Exception:
            pass
        try:
            if status != "cancelled" and self.proc.is_alive():
                self.proc.join(1.0)
        except Exception:
            pass
        log.info("optimizer worker %s: %s after %.1f s (pid %s, exit code %s%s)", self.label, status,
                 self.elapsed_s(), self.pid, self.exitcode,
                 f", cancel took {self.cancel_s:.2f} s" if self.cancel_s is not None else "")


class InProcessJob:
    """The fallback: the same task on a thread of the app (cooperative cancel), with `note` saying why."""

    in_process = True

    def __init__(self, C: Any, source: Any, profile: Any, prm: dict, name: Optional[str], *, note: str,
                 label: str = "optimize", adapter: Optional[Callable] = None) -> None:
        from ..services import jobs as J
        self.note = note
        self.exitcode = None
        self.started_s = self.ready_s = self.cancel_s = None
        self.pid = os.getpid()
        self.result_bytes = 0

        self.early: Optional[dict] = None              # a cancelled run's scored designs (`early_result`)
        self.elements_unchecked = ""                   # the stop's sentence when the elements could not be found

        def work(progress, token):
            from ..progress import Cancelled
            cb = adapter(progress) if adapter is not None else progress
            try:
                out = run_task(C, source, profile, prm, name, progress=cb, cancel=lambda: token.cancelled)
            except Cancelled as exc:                   # (the stop says why none could be scored, when known)
                self.elements_unchecked = str(getattr(exc, "elements_unchecked", "") or "")
                raise
            if getattr(out.get("raw"), "stopped_early", False):
                with_meshes(out["raw"], profile)
                self.early = out                       # (the job reports "cancelled"; the sheet offers these)
            return out
        self._job = J.start_slice_job(work, ("optimize", id(self)), label, supports_progress=True)

    # the SliceJob surface
    def __getattr__(self, item):
        if item == "_job":
            raise AttributeError(item)
        return getattr(self._job, item)

    @property
    def status(self) -> str:
        s = self._job.status
        return {"error": "error"}.get(s, s)

    @property
    def running(self) -> bool:
        return self._job.running

    @property
    def result(self):
        return self._job.result

    @property
    def error(self):
        return self._job.error

    def snapshot(self) -> dict:
        d = self._job.snapshot()
        d["in_process"] = True
        return d

    def cancel(self) -> bool:
        if not self._job.running:
            return False
        self._job.cancel()
        return True

    def log_tail(self, n: int = LOG_TAIL) -> list[str]:
        return self._job.all_log_lines()[-n:]

    def wait(self, timeout: Optional[float] = None) -> bool:
        t = self._job.thread
        if t is not None:
            t.join(timeout)
        return not self._job.running


def early_result(module: str, blobs: list, profile: Any) -> Optional[dict]:
    """the run_task dict of a cancelled worker's scored designs (`candidates.stopped_early_from`, each with
    its 3D mesh made here), or None when it scored none.  Only the last pass's designs count (the 1.5 route's pass
    starts again)."""
    if not blobs:
        return None
    items = [pickle.loads(b) for b in blobs]
    last = max(int(it["info"].get("pass") or 1) for it in items)
    items = [it for it in items if int(it["info"].get("pass") or 1) == last]
    C = sys.modules.get(module) or importlib.import_module(module)
    raw = C.stopped_early_from([it["cand"] for it in items], items[-1]["info"])
    with_meshes(raw, profile)
    return {"raw": raw, "fail_layers": [fail_layers_of(c) for c in list(raw)], "env_reasons": None}


def with_meshes(raw: Any, profile: Any) -> None:
    """The 3D mesh of each design of a stopped-early result that has none (each body its own shell, as the run makes
    them); a design whose mesh fails is shown without one."""
    from .stack import stack_to_mesh
    for c in list(raw or []):
        if getattr(c, "mesh", None) is None:
            try:
                c.mesh = stack_to_mesh(c.stack, per_body=True, profile=profile)
            except Exception:
                log.warning("the 3D view of a stopped-early design", exc_info=True)


#: the original's diagnosis of the last run (candidates._DIAG_CACHE), carried to the next worker
_DIAG_CARRY: dict = {}


def start(source: Any, profile: Any, prm: dict, name: Optional[str] = None, *, label: str = "optimize",
          module: str = MODULE, adapter: Optional[Callable] = None, force_in_process: str = "",
          test_hook: str = "") -> Any:
    """Start one optimize run: a `WorkerJob` (a spawned process) — or an `InProcessJob` when a process cannot be
    used (see the module doc); its `note` then says why in one line."""
    target, why = resolve_target(module)
    if target is None or force_in_process:
        why = force_in_process or why
        C = sys.modules.get(module) or importlib.import_module(module)
        return InProcessJob(C, source, profile, prm, name, label=label, adapter=adapter,
                            note=f"Ran inside the app, not in its own process: {why}.")
    payload = dict(module=target, source=source, profile=profile, params=dict(prm), name=name,
                   diag_cache=dict(_DIAG_CARRY) or None, test_hook=test_hook)
    try:
        job = WorkerJob(payload, label=label)
    except Exception as exc:                            # the process could not start: run here, say so
        log.warning("optimizer worker could not start: %s", exc, exc_info=True)
        C = sys.modules.get(module) or importlib.import_module(module)
        return InProcessJob(C, source, profile, prm, name, label=label, adapter=adapter,
                            note=f"Ran inside the app: the optimizer process could not start "
                                 f"({exc.__class__.__name__}: {exc}).")
    return job


def carry_diagnosis(result: Optional[dict]) -> None:
    """Keep the worker's diagnosis cache for the next run (one entry, as candidates keeps it)."""
    dc = (result or {}).get("diag_cache")
    if isinstance(dc, dict) and dc:
        _DIAG_CARRY.clear()
        _DIAG_CARRY.update(dc)


__all__ = ["start", "WorkerJob", "InProcessJob", "run_task", "probe_result", "resolve_target", "accepts_chain_budget",
           "fail_layers_of", "envelope_reasons",
           "get_context", "child_executable", "carry_diagnosis", "CANCEL_GRACE_S", "CRASH_TEXT"]
