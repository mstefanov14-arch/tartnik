"""
ajslice.services.jobs — background slice jobs (promoted from ajslice.ui.jobs in 1.7.2).

Plain Python, no ``st.*`` calls, so it is tested without a browser.  The app starts one
:class:`SliceJob` per **Confirm & slice**; the job runs the shared pipeline in a daemon thread with
the ``progress=`` / ``cancel=`` keywords of the v0.3 contract (``ajslice.progress``) and keeps what
the page shows while it runs: the latest :class:`~ajslice.progress.ProgressEvent`, the log lines,
the polygons of the layer sliced last (thumbnail) and, at the end, the result or the error.

* **Cancel** sets the job's :class:`~ajslice.progress.CancelToken`; the pipeline raises
  :class:`~ajslice.progress.Cancelled` at its next check and writes nothing.  The app never installs
  a cancelled result, so the previous model stays on screen untouched.  A pipeline build without the
  v0.3 keywords cannot stop mid-slice: the job then finishes and its result is discarded.
* **Terminal**: :func:`configure_logging` adds ONE stderr handler to the ``ajslice`` logger (INFO), so
  the progress lines appear in the window that runs ``streamlit run`` (PowerShell on Windows).  The
  pipeline logs its own progress lines (``ajslice.progress``, contract P3); the job logs only its start /
  end / cancel lines (``ajslice.services.jobs``), never the events again, so nothing is printed twice.  The
  handler also drops a line identical to one printed within ``DEDUPE_S`` seconds.
* **Results** of finished slices are kept in :data:`RESULTS` (an LRU keyed on file hash + every
  input, the cache the v0.2 app had in ``st.cache_data``), so confirming the same inputs again is
  instant.

Timing values here are wall-clock measurements of this run (ours), not estimates.
"""
from __future__ import annotations

import logging
import math
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..progress import STAGES, CancelToken, Cancelled, ProgressEvent

log = logging.getLogger("ajslice.services.jobs")

POLL_S = 0.5                    # seconds between two refreshes of the progress panel while a job runs
POLL_BUDGET_S: Optional[float] = None   # how long ONE script run keeps refreshing (None = until the job ends;
#                                         the app tests set 0 to look at the panel mid-run)
LOG_LINES_SHOWN = 15            # live log lines on the page (the brief: "the last ~15 messages")
PREVIEW_EVERY_S = 1.0           # thumbnail of the latest sliced layer at most this often
DEDUPE_S = 3.0                  # terminal: the same line within this many seconds is printed once
MAX_LOG_LINES = 2000            # kept per job (the page shows the last LOG_LINES_SHOWN; the expander more)


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def fmt_duration(seconds: Optional[float]) -> str:
    """42 s · 3 min 05 s · 1 h 02 min ('—' when unknown)."""
    if seconds is None or not math.isfinite(float(seconds)) or seconds < 0:
        return "—"
    s = float(seconds)
    if s < 10:
        return f"{s:.1f} s"
    if s < 60:
        return f"{s:.0f} s"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m} min {sec:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


# --------------------------------------------------------------------------- #
# terminal logging (the PowerShell window running `streamlit run`)
# --------------------------------------------------------------------------- #
class _StderrHandler(logging.StreamHandler):
    """Writes to the CURRENT sys.stderr (pytest and Streamlit may swap it after the handler is made)."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


class _DedupeFilter(logging.Filter):
    """Drop a message identical to one passed within `window_s` seconds (pipeline + app log the same line)."""

    def __init__(self, window_s: float = DEDUPE_S) -> None:
        super().__init__()
        self.window_s = float(window_s)
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:                                # never break logging over a bad format string
            return True
        now = time.monotonic()
        with self._lock:
            if len(self._seen) > 2000:
                self._seen = {m: t for m, t in self._seen.items() if now - t < self.window_s}
            t = self._seen.get(msg)
            if t is not None and now - t < self.window_s:
                return False
            self._seen[msg] = now
        return True


def configure_logging(level: int = logging.INFO) -> logging.Handler:
    """Idempotent: one stderr handler on the ``ajslice`` logger at INFO, with the de-duplicating filter.

    Propagation is left on (other handlers — e.g. pytest's — still see the records); with
    ``streamlit run`` nothing else prints them, so each line appears once."""
    lg = logging.getLogger("ajslice")
    for h in lg.handlers:
        if getattr(h, "_ajslice_app", False):
            return h
    h = _StderrHandler()
    h._ajslice_app = True                               # type: ignore[attr-defined]
    h.setLevel(level)
    h.setFormatter(logging.Formatter("%(asctime)s ajslice  %(message)s", "%H:%M:%S"))
    h.addFilter(_DedupeFilter(DEDUPE_S))
    lg.addHandler(h)
    if lg.level == logging.NOTSET or lg.level > level:
        lg.setLevel(level)
    return h


# --------------------------------------------------------------------------- #
# finished results (LRU)
# --------------------------------------------------------------------------- #
class ResultCache:
    """Thread-safe LRU of finished slices: key = ("stl", sha256, profile JSON, height, scale, passes,
    cal box, name). Shared by every browser session of one app process (as st.cache_data was)."""

    def __init__(self, max_entries: int = 3) -> None:
        self.max_entries = int(max_entries)
        self._d: "OrderedDict[Any, Any]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._d:
                return None
            self._d.move_to_end(key)
            return self._d[key]

    def put(self, key, value) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.max_entries:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._d

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)


RESULTS = ResultCache(3)


# --------------------------------------------------------------------------- #
# the job
# --------------------------------------------------------------------------- #
@dataclass
class LogLine:
    t_s: float            # seconds since the job started (wall clock, ours)
    stage: str
    message: str

    def text(self) -> str:
        return f"+{self.t_s:7.1f} s  {self.message}"


class SliceJob:
    """One slice running in a daemon thread.  `fn(progress, cancel)` does the work and returns the
    result (the app passes a closure over ``helpers.run_pipeline``)."""

    def __init__(self, key: Any, label: str, *, n_layers: Optional[int] = None,
                 est_seconds: Optional[float] = None, supports_progress: bool = True,
                 meta: Optional[dict] = None) -> None:
        self.key = key
        self.label = label
        self.n_layers_expected = n_layers
        self.est_seconds = est_seconds
        self.supports_progress = bool(supports_progress)
        self.meta = dict(meta or {})
        self.token = CancelToken()
        self.status = "pending"                         # pending | running | done | cancelled | error
        self.result: Any = None
        self.error: Optional[str] = None
        self.t0 = time.monotonic()
        self.t_end: Optional[float] = None
        self.started_wall = time.strftime("%H:%M:%S")
        self.log: deque[LogLine] = deque(maxlen=MAX_LOG_LINES)
        self.last: Optional[ProgressEvent] = None
        self.stages: list[str] = []
        self.n_events = 0
        self.preview: Any = None                        # list[shapely Polygon] of the layer sliced last
        self.preview_k: Optional[int] = None
        self.preview_stage = ""                         # the stage that sent the preview (U-F3)
        self.preview_seq = 0
        self._preview_t = -math.inf
        self.thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.cancel_requested_s: Optional[float] = None

    # ------------------------------------------------------------- state
    @property
    def running(self) -> bool:
        return self.status in ("pending", "running")

    @property
    def cancelling(self) -> bool:
        return self.running and self.token.cancelled

    def elapsed_s(self) -> float:
        end = self.t_end if self.t_end is not None else time.monotonic()
        return end - self.t0

    # ------------------------------------------------------------- inputs
    def on_event(self, ev: ProgressEvent) -> None:
        """The ProgressCallback handed to the pipeline (called from the job thread)."""
        stage = str(getattr(ev, "stage", "") or "")
        msg = str(getattr(ev, "message", "") or "")
        now = time.monotonic()
        with self._lock:
            self.n_events += 1
            self.last = ev
            if stage and stage not in self.stages:
                self.stages.append(stage)
            if msg:
                self.log.append(LogLine(now - self.t0, stage, msg))
            pv = getattr(ev, "preview", None)
            if pv is not None and now - self._preview_t >= PREVIEW_EVERY_S * 0.999:
                self.preview, self.preview_k = list(pv), getattr(ev, "k", None)
                self.preview_stage = stage
                self.preview_seq += 1
                self._preview_t = now
        # not logged here: the pipeline prints its own progress lines to the terminal (contract P3)

    def note(self, message: str, stage: str = "") -> None:
        """An app-level line (job start / end): page log + terminal."""
        with self._lock:
            self.log.append(LogLine(time.monotonic() - self.t0, stage, message))
        log.info(message)

    def cancel(self) -> None:
        if self.running and not self.token.cancelled:
            self.cancel_requested_s = self.elapsed_s()
            self.token.cancel()
            self.note("cancel requested by the user"
                      + ("" if self.supports_progress else " — this pipeline build cannot stop mid-slice; "
                         "the result will be discarded when it ends"), self.stage)

    # ------------------------------------------------------------- views
    @property
    def stage(self) -> str:
        ev = self.last
        return str(getattr(ev, "stage", "") or ("load" if self.running else ""))

    def snapshot(self) -> dict:
        """Everything the progress panel draws, copied under the lock."""
        with self._lock:
            ev = self.last
            lines = [ln.text() for ln in list(self.log)[-LOG_LINES_SHOWN:]]
            return dict(
                label=self.label, status=self.status, stage=str(getattr(ev, "stage", "") or ""),
                message=str(getattr(ev, "message", "") or ""),
                fraction=getattr(ev, "fraction", None), k=getattr(ev, "k", None),
                n_layers=getattr(ev, "n_layers", None) or self.n_layers_expected,
                elapsed_s=self.elapsed_s(), eta_s=getattr(ev, "eta_s", None),
                pipeline_elapsed_s=getattr(ev, "elapsed_s", None),
                stages=list(self.stages), n_events=self.n_events, log=lines, n_log=len(self.log),
                preview=self.preview, preview_k=self.preview_k, preview_seq=self.preview_seq,
                preview_stage=self.preview_stage,
                cancelling=self.token.cancelled and self.running, supports_progress=self.supports_progress,
                est_seconds=self.est_seconds, error=self.error)

    def all_log_lines(self) -> list[str]:
        with self._lock:
            return [ln.text() for ln in self.log]

    # ------------------------------------------------------------- running
    def start(self, fn: Callable[[Callable[[ProgressEvent], None], CancelToken], Any]) -> "SliceJob":
        self.thread = threading.Thread(target=self._run, args=(fn,), name=f"ajslice-slice-{self.label}",
                                       daemon=True)
        self.status = "running"
        self.thread.start()
        return self

    def _run(self, fn) -> None:
        est = f", estimate {fmt_duration(self.est_seconds)} (ours)" if self.est_seconds else ""
        n = f"{self.n_layers_expected:,} layers" if self.n_layers_expected else "layer count unknown"
        self.note(f"slice started: {self.label} — {n}{est}", "load")
        # The outcome is decided first; the end time and the last log line are written BEFORE the status
        # flips, so whoever sees `running` turn False (the page) also sees the complete log.
        status, result, error, line, stage = "error", None, None, "", self.stage
        try:
            res = fn(self.on_event, self.token)
        except Cancelled:
            status, line = "cancelled", "slice cancelled after {t}; nothing was written"
        except BaseException as exc:                    # report, never kill the app
            error = exc.__class__.__name__ + (f": {exc}" if str(exc) else "")
            log.error("slice failed: %s\n%s", error, traceback.format_exc())
            line = f"slice failed: {error}"
        else:
            if self.token.cancelled:                    # a pipeline without cancel support ran to the end
                status, line = "cancelled", "slice cancelled; the finished result was discarded ({t})"
            elif getattr(res, "plan", True) is None:   # run_pipeline reports problems in .errors
                result = res
                error = "; ".join(getattr(res, "errors", []) or ["no plan"])
                line = f"slice failed: {error}"
            else:
                status, result, line, stage = "done", res, "slice finished in {t}", "done"
        self.t_end = time.monotonic()
        self.result, self.error = result, error
        self.note(line.replace("{t}", fmt_duration(self.elapsed_s())), stage or self.stage)
        self.status = status


def start_slice_job(fn, key, label, **kw) -> SliceJob:
    """Create a SliceJob and start it (see SliceJob for the keywords)."""
    return SliceJob(key, label, **kw).start(fn)


def thumb_caption(snap: dict) -> str:
    """Caption of the progress thumbnail. The pipeline sends previews while it slices / classifies; the
    SUPPORT stage sends none (blind v0.3, 4.5), so the last thumbnail stays and the caption says which
    stage drew it and which stage runs now (U-F3)."""
    k, src, cur = snap.get("preview_k"), snap.get("preview_stage") or "", snap.get("stage") or ""
    what = f"k={k}: " if k is not None else ""
    if not src or src == cur or cur in ("", "done"):
        return f"{what}latest sliced layer (thumbnail, about once a second)"
    # no k of the running stage here: the caption changes only with the stage, so the image is not sent
    # again on every poll
    return (f"{what}latest sliced layer, from the {src} stage — the {cur} stage sends no thumbnail "
            "(its progress is in the bar above)")


def progress_line(snap: dict) -> str:
    """The text on the progress bar: stage · layer k/N · % · elapsed · ETA (ours: wall clock)."""
    parts = [snap.get("stage") or ("cancelling" if snap.get("cancelling") else "starting")]
    k, n = snap.get("k"), snap.get("n_layers")
    if k is not None and n:
        parts.append(f"layer {int(k) + 1:,}/{int(n):,}")
    elif n:
        parts.append(f"{int(n):,} layers")
    f = snap.get("fraction")
    if f is not None:
        parts.append(f"{float(f):.0%}")
    parts.append(f"elapsed {fmt_duration(snap.get('elapsed_s'))}")
    eta = snap.get("eta_s")
    parts.append(f"ETA {fmt_duration(eta)}" if eta is not None else "ETA —")
    return " · ".join(parts)


def stage_track(snap: dict) -> str:
    """'load ✓ · repair ✓ · slice ▶ · classify · …' — only stages the pipeline has reported get a mark;
    the consumer does not depend on any stage being present (contract)."""
    seen = list(snap.get("stages") or [])
    cur = snap.get("stage")
    running = snap.get("status") in ("pending", "running")
    out = []
    for s in STAGES:
        if s == cur and running:
            out.append(f"**{s} ▶**")
        elif s in seen:
            out.append(f"{s} ✓")
        else:
            out.append(f":gray[{s}]")
    extra = [s for s in seen if s not in STAGES]           # a stage name the contract does not list
    return " · ".join(out + [f"{s} ✓" for s in extra])


__all__ = ["thumb_caption", "POLL_S", "POLL_BUDGET_S", "LOG_LINES_SHOWN", "PREVIEW_EVERY_S", "DEDUPE_S", "fmt_duration",
           "configure_logging", "ResultCache", "RESULTS", "LogLine", "SliceJob", "start_slice_job",
           "progress_line", "stage_track"]
