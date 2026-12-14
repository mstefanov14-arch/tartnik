"""
ajslice.pipeline — the ONE slice pipeline shared by the CLI, the desktop app and batch workflows.

    load → repair → scale/centre → slice → classify → run_all_checks → SUPPORT (R2)
         → overhang (mesh, OVERHANG flag) + per-column lean report → BuildPlan

Interface frozen 2026-10-23 (v0.2 build). The CLI and app call  `slice_stl` /
`slice_mesh_obj` and read `SliceResult.summary()`; they never re-assemble the stages themselves.
Signatures and the v0.2-frozen summary keys are stable; keys are only ever ADDED.

Input errors raise BEFORE slicing (fix round A4; the CLI turns them into one `error:` line, exit 2):
FileNotFoundError for a missing file; ValueError for an empty, unreadable or zero-face mesh and for a
target height or scale that is not a positive finite number.  Other degenerate meshes never raise
(zero height, open, below z = 0, everything sub-trace): the result has 0 features (or fewer) and a note
that says why; an open mesh whose slices cannot close also gets an OPEN_MESH flag (WARN; FAIL when the
mesh yields 0 features).

The lean report and the SUPPORT check use the user's layer-height ESTIMATE — every basis line says
so ([ASSUMED]).

v0.3 (2026-10-24, contract `ajslice/progress.py`): `progress=` / `cancel=` / `workers=` on `slice_mesh_obj`
and `slice_stl` (events for every stage, per-layer events at least every 1 % of the layers — every layer
below 100 — with fraction / elapsed / ETA and a preview of the layer just sliced about once a second; the
same lines go to the `ajslice.progress` logger at INFO, per-layer lines at most once a second);
`estimate_slice`, `suggest_scale`; `SliceResult.layer_status()` / `failure_ranges()` and the summary keys
`failure_ranges`, `layer_status_counts`, `workers`.  `workers=None` → min(4, CPUs − 1); `workers=1` →
serial; the slice, classify and SUPPORT stages run on a spawn process pool when workers > 1 and there are at
least `slicer.parallel.PARALLEL_MIN_LAYERS` layers — the result is identical to the serial run.

v0.4 (2026-10-24; contract `ajslice/explain.py`): SUPPORT is judged on the cross-sections (routing-
independent, with a per-layer size rule — docs/classify_rules.md §11); identical sections reuse their paths;
`SliceResult.section(k)` / `explain_layer(k)`; the mesh OVERHANG flag makes a layer red only where its own failing
surface is ≥ OVERHANG_LAYER_SHARE of the slab; `summary()["print_time"]` (path length / scan speed, ours);
`estimate_print_time`; `suggest_scale` keeps ×1 only up to MAX_SUGGEST_PRINT_H = 12 h of deposition and never
suggests fewer than MIN_SUGGEST_LAYERS layers (50 until v1.3, one since).

v0.4.1 / v0.4.2 (2026-10-25): any real overhang FAILs (no size rule); the mesh OVERHANG
check marks a layer amber at most (OVERHANG_LAYER_MAX_RANK); 3D edge fillets / chamfers at the bottom and top edges
are squared off before classification (`slicer/fillets.py`, `square_fillets=True`, `summary()["fillets"]`); the
explanation leads with the reason for the layer's colour; a one-hole wall up to 1.5 line widths THICK is one ring.
"""
from __future__ import annotations

import contextvars
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .model import BuildPlan, Flag, ProcessProfile, Severity, printed_arc_radius_for, record_dict, um
from .progress import (LAYER_CONFIRM, SECONDS_CONFIRM, STAGES, CancelToken, Cancelled, FailureRange, LayerStatus,
                       SCOPE_STOP, ProgressCallback, ProgressEvent, ScaleSuggestion, SliceEstimate, WorkCounts, poll,
                       stop_point, stop_requested, stop_scope)
from .rules.constraints import run_all_checks, summarize

plog = logging.getLogger("ajslice.progress")
log = logging.getLogger(__name__)

_SEV_ORDER = {Severity.FAIL: 0, Severity.WARN: 1, Severity.INFO: 2}
SUBTRACE_HINT_FRACTION = 0.05      # note "run min-scale" when > 5 % of contour area is sub-trace


# letters NFKD does not decompose to ASCII (fix round A6); "µ"/"μ" → "u" as in "um"
_ASCII_FOLD = {"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D",
               "ł": "l", "Ł": "L", "þ": "th", "Þ": "Th", "ð": "d", "Ð": "D", "ı": "i", "µ": "u", "μ": "u"}


def safe_command_name(stem: str) -> str:
    """File stem → AutoLISP command name: ASCII letters, digits and ``_`` only; no leading digit; ≤ 48 chars.

    Accented letters are folded to ASCII first ("pièce" → "piece", "Größe" → "Grosse",
    "60µm" → "60um"); every other character becomes ``"_"``; a leading digit gets an ``"M_"`` prefix
    (``"2D part"`` → ``"M_2D_part"``); a stem with no letters or digits becomes ``"Sliced_part"``. A stem that
    is already a legal name is returned unchanged."""
    import unicodedata
    folded = []
    for ch in stem:
        if ch in _ASCII_FOLD:
            folded.append(_ASCII_FOLD[ch])
            continue
        for c in unicodedata.normalize("NFKD", ch):
            if not unicodedata.combining(c):
                folded.append(c)
    s = "".join(ch if (ch.isascii() and (ch.isalnum() or ch == "_")) else "_" for ch in "".join(folded))
    if not s.strip("_"):
        s = "Sliced_part"
    if s[0].isdigit():
        s = "M_" + s
    return s[:48]


def _xy_um(xy) -> Optional[list[float]]:
    return None if xy is None else [round(um(float(xy[0])), 1), round(um(float(xy[1])), 1)]


# --------------------------------------------------------------------------- #
# progress (v0.3 contract: ajslice/progress.py)
# --------------------------------------------------------------------------- #
#: Share of the run each stage takes, for the overall `fraction` of jobs that time no sample layers (a section
#: stack) and for the ETA of a stage with no prediction (ours, rounded from the P1 runs below 1,000 layers: Eiffel
#: 750 µm 0.47 / 0.38 / 0.02 and the test plate at its suggested scale 0.18 / 0.47 / 0.30 for slice / classify /
#: support).  A mesh job with a progress consumer re-weights from 3 timed sample layers (`_Reporter.calibrate`).
#: Only progress uses them; a skipped stage simply moves the bar on.
STAGE_WEIGHTS = {"load": 0.01, "repair": 0.02, "scale": 0.01, "slice": 0.30, "classify": 0.42, "checks": 0.01,
                 "support": 0.18, "overhang": 0.01, "report": 0.04}
PREVIEW_EVERY_S = 1.0      # a preview (the layer just sliced) about once a second
EVENT_EVERY_S = 1.0        # per-layer events: every whole percent, and at least this often on slow layers
HEARTBEAT_S = 2.0          # no event for this long (one heavy layer, the rule checks) → "still working" event
LOG_EVERY_S = 1.0          # per-layer log lines at most once a second (stage lines always)


class _Reporter:
    """Turns stage / per-layer hooks into `ProgressEvent`s (callback) and `ajslice.progress` INFO lines, and
    checks the cancel token at every hook.  Per-layer events: every layer when the stage has < 100 layers,
    else whenever the stage crosses a whole percent (so ≥ 1 event per 1 % of the layers) or EVENT_EVERY_S
    has passed since the last event (slow layers)."""

    def __init__(self, callback: Optional[ProgressCallback], cancel: Optional[CancelToken],
                 t0: Optional[float] = None) -> None:
        self.cb = callback
        self.cancel = cancel
        self.t0 = time.perf_counter() if t0 is None else t0
        self.w = dict(STAGE_WEIGHTS)
        self.total_w = sum(self.w.values())
        self.done_w = 0.0
        self.stage: Optional[str] = None
        self.t_stage = self.t0
        self.durations: dict[str, float] = {}
        self._last_f = 0.0
        self._pct = None
        self._t_preview = -math.inf
        self._t_log = -math.inf
        self._t_emit = -math.inf
        self._t_real = self.t0
        self._last: Optional[tuple] = None          # (message, fraction, k, n) of the last real event
        self._lock = threading.RLock()
        self._hb: Optional[threading.Thread] = None
        self._hb_stop = threading.Event()
        self.n_events = 0
        # the time-left estimate (`_eta`): predicted seconds per stage and how they spread over the layers
        # (`calibrate`, from timed sample layers), and the current per-layer step: (verb, span), when it started,
        # its share done
        self.prior: dict[str, float] = {}
        self.shape: dict[str, tuple] = {}
        self._step_key: Optional[tuple] = None
        self._t_step = self.t0
        self._t_hook: Optional[float] = None
        self._q = 0.0
        self._stage_ended = False
        self._step: Optional[tuple[int, int]] = None      # the last per-layer hook's (done, total)
        self.work = WorkCounts()

    # heartbeat: a daemon thread re-emits the current step when HEARTBEAT_S pass without an event, so a heavy
    # layer or a one-step stage never looks frozen.  It never raises into the pipeline (a callback error in the
    # heartbeat thread is logged and dropped) and it never checks the cancel token (the pipeline thread does).
    def start_heartbeat(self) -> None:
        if self._hb is not None or (self.cb is None and not plog.isEnabledFor(logging.INFO)):
            return
        self._hb = threading.Thread(target=self._beat, name="ajslice-progress-heartbeat", daemon=True)
        self._hb.start()

    def stop_heartbeat(self) -> None:
        self._hb_stop.set()
        if self._hb is not None:
            self._hb.join(timeout=10)
            self._hb = None

    def _beat(self) -> None:
        while not self._hb_stop.wait(HEARTBEAT_S / 4):
            try:
                with self._lock:
                    now = time.perf_counter()
                    if self._last is None or self.stage in (None, "done") or now - self._t_emit < HEARTBEAT_S:
                        continue
                    msg, f, k, n = self._last
                    self._emit(f"{msg} — still working ({now - self._t_real:.0f} s)", f, k=k, n=n,
                               log_it=now - self._t_log >= 5 * LOG_EVERY_S, heartbeat=True)
            except Exception as exc:                     # a consumer error must not kill the slice
                log.debug("progress heartbeat: %s", exc)

    def check(self) -> None:
        if self.cancel is not None:
            self.cancel.check()
        poll()                                   # a slice handed no cancel, inside a run the user can stop

    def stop_point(self) -> None:
        """A stop point for the steps between the hooks: the user's stop only (`progress.stop_point`), never a
        budget — it decides nothing but "stop now"."""
        stop_point(self.cancel)
        poll()

    def _fraction(self, stage_fraction: float) -> float:
        w = self.w.get(self.stage or "", 0.0)
        f = min(1.0, (self.done_w + w * min(max(stage_fraction, 0.0), 1.0)) / max(self.total_w, 1e-12))
        self._last_f = max(self._last_f, f)                # never moves back (e.g. after `calibrate`)
        return self._last_f

    def calibrate(self, est_s: dict[str, float], shape: Optional[dict[str, tuple]] = None) -> None:
        """Seconds-based stage weights for this job: finished stages at their real duration, the current one
        at its elapsed time, the rest at `est_s` (from timing a few sample layers, `_sample_costs`).
        `est_s` is also the prior of the time-left estimate (`_eta`); `shape` = {stage: (sample positions as a share
        of the layers, seconds per layer there)} spreads a stage's prior over its layers (else evenly)."""
        now = time.perf_counter()
        self.prior = {st: max(float(v), 0.0) for st, v in est_s.items()}
        self.shape = {}
        for st, (pos, cost) in (shape or {}).items():
            pos, cost = np.asarray(pos, dtype=float), np.clip(np.asarray(cost, dtype=float), 0.0, None)
            if len(pos) == 0 or not np.all(np.isfinite(cost)) or float(cost.sum()) <= 0.0:
                continue
            o = np.argsort(pos)
            x = np.linspace(0.0, 1.0, 201)
            dens = np.interp(x, pos[o], cost[o])
            cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]))])
            if cum[-1] > 0.0:
                self.shape[st] = (x, cum / cum[-1])
        w = {st: 0.0 for st in STAGE_WEIGHTS}
        w.update(self.durations)
        if self.stage is not None:
            w[self.stage] = now - self.t_stage
        for st, v in est_s.items():
            if st in w and st not in self.durations and st != self.stage:
                w[st] = max(float(v), 1e-3)
        self.w = w
        self.done_w = sum(self.durations.get(st, 0.0) for st in STAGE_WEIGHTS)
        self.total_w = sum(w.values())

    def _eta(self, now: float) -> Optional[float]:
        """Seconds left (ours), from the run's own measured rates.  Later stages: each at its prediction × c, c = real
        ÷ predicted seconds of the stages already finished (a stage with no prediction: its STAGE_WEIGHTS share at
        the rate the finished stages ran).  The current stage's per-layer pass: its predicted seconds still to do
        (spread over the layers by `shape`) × a rate, real ÷ predicted seconds, that moves from c to the pass's own
        as the predicted share done u grows (u × own + (1 − u) × c); with no prediction, the pass's own rate per
        layer.  A preparation step before the pass: its own rate, then the whole pass.  None when nothing has been
        measured or predicted yet."""
        cur = self.stage
        if cur is None or cur not in STAGES or cur == "done":
            return None
        real = sum(v for st, v in self.durations.items() if self.prior.get(st, 0.0) > 0.0)
        pred = sum(self.prior[st] for st in self.durations if self.prior.get(st, 0.0) > 0.0)
        c = real / pred if pred > 0.0 and real > 0.0 else 1.0
        w_done = sum(STAGE_WEIGHTS.get(st, 0.0) for st in self.durations)
        s_done = sum(self.durations.values())

        def predicted(st: str) -> Optional[float]:
            if st in self.prior:
                return self.prior[st] * c
            if w_done > 0.0 and s_done > 0.0:
                return STAGE_WEIGHTS.get(st, 0.0) * s_done / w_done
            return None
        p_cur = predicted(cur)
        e = now - self._t_step
        if self._stage_ended:
            left = 0.0
        elif self._step_key is not None and self._step_key[1][1] >= 1.0:      # the stage's per-layer pass
            q = self._q
            if cur in self.prior and self.prior[cur] > 0.0:
                p = self.prior[cur]
                sh = self.shape.get(cur)
                u = float(np.interp(q, sh[0], sh[1])) if sh is not None else q
                # rate = the pass's own (e ÷ p·u) for the predicted share done u, c for the rest (1 − u)
                left = (1.0 - u) * (e + (1.0 - u) * c * p)
            elif q > 0.0:
                left = e * (1.0 - q) / q
            elif p_cur is not None:
                left = p_cur
            else:
                return None
        elif self._step_key is not None:                                    # a preparation step, then the pass
            q = self._q
            left = (e * (1.0 - q) / q if q > 0.0 else 0.0) + (p_cur or 0.0)
        elif p_cur is not None:
            left = max(p_cur - (now - self.t_stage), 0.0)
        else:
            return None
        for st in STAGES[STAGES.index(cur) + 1:]:
            if st == "done":
                continue
            q_ = predicted(st)
            if q_ is None:
                return None
            left += q_
        return left

    def _emit(self, message: str, fraction: Optional[float], *, k=None, n=None, preview=None,
              log_it: bool = True, heartbeat: bool = False) -> None:
        with self._lock:
            self._emit_locked(message, fraction, k=k, n=n, preview=preview, log_it=log_it, heartbeat=heartbeat)

    def _emit_locked(self, message: str, fraction: Optional[float], *, k=None, n=None, preview=None,
                     log_it: bool = True, heartbeat: bool = False) -> None:
        now = time.perf_counter()
        elapsed = now - self.t0
        eta = None
        if fraction is not None:
            if fraction >= 1.0:
                eta = 0.0
            elif fraction >= 0.02 and elapsed >= 0.5:
                eta = self._eta(now)
                if eta is None:                    # nothing measured or predicted yet: the bar's own share
                    eta = elapsed * (1.0 - fraction) / fraction
        step = self._step if k is not None else None
        ev = ProgressEvent(stage=self.stage or "load", message=message, fraction=fraction, k=k, n_layers=n,
                           elapsed_s=elapsed, eta_s=eta, preview=preview,
                           units_done=None if step is None else step[0], units_total=None if step is None else step[1],
                           work=self.work if self.stage == "done" else None)
        self.n_events += 1
        self._t_emit = now
        if not heartbeat:
            self._last, self._t_real = (message, fraction, k, n), now
        if log_it:
            plog.info("%s: %s | %.1f s%s", ev.stage, message, elapsed,
                      "" if eta is None else f", ETA {_fmt_s(eta)}")
            self._t_log = now
        if self.cb is not None:
            self.cb(ev)

    def begin(self, stage: str, message: str) -> None:
        """Start a stage (the previous one counts as finished)."""
        self.check()
        now = time.perf_counter()
        if self.stage is not None:
            self.done_w += self.w.get(self.stage, 0.0)
            self.durations[self.stage] = self.durations.get(self.stage, 0.0) + now - self.t_stage
        self.stage, self.t_stage, self._pct = stage, now, None
        self._step_key, self._t_hook, self._step, self._q, self._stage_ended = None, None, None, 0.0, False
        self._emit(message, self._fraction(0.0))

    def end(self, message: str) -> None:
        """A stage's result line (the stage stays current until the next `begin`)."""
        self._stage_ended = True
        self._emit(message, self._fraction(1.0))
        self.check()

    def layer(self, verb: str, done: int, total: int, k: Optional[int], polys=None,
              span: tuple[float, float] = (0.0, 1.0)) -> None:
        """Per-layer hook (`on_layer(done, total, k, polygons)` of the slicer stages); `span` = the share of
        the stage this step covers (classify: preparation, then the per-layer pass)."""
        self.check()
        if total <= 0:
            return
        now = time.perf_counter()
        with self._lock:                              # the time-left estimate's step: a new (verb, span) starts one
            if (verb, tuple(span)) != self._step_key:
                self._step_key = (verb, tuple(span))
                self._t_step = self.t_stage if self._t_hook is None else self._t_hook
            self._t_hook, self._step, self._q = now, (done, total), min(max(done / total, 0.0), 1.0)
        pct = int(100 * done // total)
        key = (verb, pct)
        if total >= 100 and key == self._pct and done < total and now - self._t_emit < EVENT_EVERY_S:
            return                                  # same whole percent and < 1 s since the last event
        self._pct = key
        preview = None
        if polys is not None and len(polys) and now - self._t_preview >= PREVIEW_EVERY_S:
            preview = list(polys)
            self._t_preview = now
        f = done / total
        word = verb if verb.endswith(("layer", "track")) else verb + " layer"
        self._emit(f"{word} {done}/{total} ({100 * f:.0f} %)", self._fraction(span[0] + (span[1] - span[0]) * f),
                   k=k, n=total, preview=preview, log_it=(done == total or now - self._t_log >= LOG_EVERY_S))

    def hook(self, verb: str, span: tuple[float, float] = (0.0, 1.0)):
        return lambda done, total, k, polys=None: self.layer(verb, done, total, k, polys, span=span)

    def counted_hook(self, verb: str, count: str, span: tuple[float, float] = (0.0, 1.0)):
        """`hook`, and `work.<count>` = the layers the step plans (its `total`): a step's result exists only once
        every one of them is done, so on a finished run this is the work done, whatever the workers."""
        def on_layer(done, total, k, polys=None):
            setattr(self.work, count, max(getattr(self.work, count), int(total)))
            self.layer(verb, done, total, k, polys, span=span)
        return on_layer

    def prep_hook(self):
        """`classify(on_prep=)`: (what, done, total, k, span) → a per-step event in the classify stage."""
        return lambda what, done, total, k, span: self.layer(what, done, total, k, None, span=span)

    def done(self, message: str) -> None:
        """Final event: fraction 1, ETA 0 (no cancel check — the result is complete)."""
        self.stage, self.done_w = "done", self.total_w
        self._emit(message, 1.0)


def _fmt_s(s: float) -> str:
    """0.6 s / 12 s / 3.4 min / 2.1 h."""
    if s < 9.95:
        return f"{s:.1f} s"
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


# --------------------------------------------------------------------------- #
# per-layer printability status (v0.3, P5)
# --------------------------------------------------------------------------- #
_SEV_RANK = {"ok": 0, "info": 1, "warn": 2, "fail": 3}
_RANK_SEV = {v: k for k, v in _SEV_RANK.items()}
_FLAG_RANK = {Severity.INFO: 1, Severity.WARN: 2, Severity.FAIL: 3}
#: per-layer bookkeeping INFO lines (counts, not findings) — they do not make a layer "info"
STATUS_IGNORED_CODES = ("LAYER", "CLASSIFY")
#: v0.4 (S2) [ASSUMED]: share of a layer slab's mesh surface that must be below critical for the mesh OVERHANG
#: flag to make THAT layer red (when the model fails the 1 % mesh check); None = v0.3 (every layer a failing face
#: enters is red).  For the maintainer to confirm.
OVERHANG_LAYER_SHARE: Optional[float] = 0.01
#: v0.4.1 (2026-10-25) [ASSUMED] — for the maintainer to confirm: the mesh OVERHANG check marks a layer at most WARN
#: (rank 2, amber), and only where its slab share ≥ OVERHANG_LAYER_SHARE; whether a layer FAILs on overhangs is
#: decided by its cross-section (SUPPORT).  Why: the two checks measure the same physics with different
#: tolerances and disagreed on the vase at the v0.4 suggested size (225 of 941 layers red from the mesh check
#: alone while the explanation said "a small real overhang (WARN)"), and the mesh check counts internal faces of
#: overlapping components (test plate k = 7).  The model-level mesh verdict (1 % of the surface) is unchanged.
#: None restores v0.4 (red at ≥ the slab share, amber elsewhere).
OVERHANG_LAYER_MAX_RANK: Optional[int] = 2

# v1.8 (E5, found by E4): a check that raises never lets a model pass silently.  Before, a check stage that raised left
# a note ("SUPPORT check failed: …") and no verdict, so its FAILs vanished (the v1.6 mug at 300-LFP: 49 FAIL layers →
# 20, no error shown).  Now the result carries a FAIL flag of this code: on the model (k None — every layer of the
# status counts it as FAIL, because none of them was checked) and, when the check knows it, on the layer where it
# raised.  The user's stop and a chain budget's stop (`Cancelled`) are never turned into it.
CHECK_ERROR = "CHECK_ERROR"


class CheckError(RuntimeError):
    """A design whose slice carries a CHECK_ERROR flag (E5): the optimizer raises it to skip that design as a defect
    of the program (`optimize.candidates`), never to offer it as printable."""


def check_error_flag(check: str, exc: BaseException, k: Optional[int] = None) -> Flag:
    """The FAIL flag of a check that raised (E5), in plain words: which check, that it is a defect of the program and
    not a finding about the model, and that the result is not checked."""
    said = str(exc).splitlines()[0] if str(exc) else ""
    where = f" on layer {k}" if k is not None else ""
    msg = (f"the {check} could not be completed{where}: the program stopped with an error "
           f"({exc.__class__.__name__}{': ' + said if said else ''}). This is a defect of the program, not a finding "
           f"about the model: this result is not checked and must not be treated as printable.")
    f = Flag(Severity.FAIL, CHECK_ERROR, msg, k=k)
    f.ajslice_check = check                            # v1.8 (E5c): which check and which error, as facts (never read
    f.ajslice_error = exc.__class__.__name__ + (": " + said if said else "")   # back out of the sentence)
    return f


def check_error_flags(check: str, exc: BaseException) -> list:
    """The model's CHECK_ERROR flag, and the layer's when the check named the layer it raised on (``exc.ajslice_layer``,
    set by `slicer.support`)."""
    k = getattr(exc, "ajslice_layer", None)
    out = [check_error_flag(check, exc)]
    if k is not None:
        out.append(check_error_flag(check, exc, int(k)))
    return out


def check_errors(res) -> list:
    """The CHECK_ERROR flags of a slice result (or a plan), [] when every check ran."""
    plan = getattr(res, "plan", res)
    return [f for f in (getattr(plan, "flags", None) or []) if f.code == CHECK_ERROR]


def _code_order(codes: dict[str, int]) -> tuple[str, ...]:
    """FAIL codes first, then WARN, alphabetical within a severity."""
    return tuple(c for c, _ in sorted(codes.items(), key=lambda t: (-t[1], t[0])))


@dataclass
class SliceResult:
    plan: BuildPlan
    mesh: Any                          # prepared trimesh.Trimesh (scaled, centred, repaired)
    mesh_report: dict = field(default_factory=dict)
    repairs: list[str] = field(default_factory=list)
    overhang: Any = None               # slicer.overhang.OverhangReport | None
    lean_report: list[dict] = field(default_factory=list)
    scale_note: str = ""
    notes: list[str] = field(default_factory=list)
    # v0.2 additions
    support: Any = None                # slicer.support.SupportReport | None
    classify_counts: dict = field(default_factory=dict)
    strut_width_mm: dict = field(default_factory=dict)
    near_miss: list = field(default_factory=list)     # [(k, un-tilted diameter mm)]
    slice_stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    # v0.3
    workers: int = 1                   # processes used for the per-layer stages (1 = serial)
    z_tol_layers: float = 1e-3         # P-F1: float32 z tolerance in layers (layer count + face → layer mapping)
    # v0.4.2: 3D edge fillets squared off before classification (slicer.fillets.EdgeFillet)
    fillets: list = field(default_factory=list)
    # v0.6: thin-feature mode + slicer.widen totals / gap check; the separate Z factor of a size-to-fit (None = uniform)
    widen: dict = field(default_factory=dict)
    z_scale: Optional[float] = None
    # counts of the work the run did (`progress.WorkCounts`; the same whatever the workers, machine or load)
    work: WorkCounts = field(default_factory=WorkCounts)
    # v0.4: cached sections / layer ranks (not part of the result's value)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def travel(self) -> dict:
        """lisp.order.plan_travel of the plan in its print order (cached)."""
        key = ("travel", getattr(self.plan, "order", "rows"), self.plan.predicted_features())
        starts = (bool(getattr(self.plan, "alternate_starts", False)), bool(getattr(self.plan, "lead_in", False)))
        if any(starts):                            # alternate starts / lead-in (lisp.order): a travel of their own
            key += starts
        if key not in self._cache:
            from .lisp.order import plan_travel
            try:
                self._cache[key] = plan_travel(self.plan)
            except Exception as exc:              # report, never fatal
                self._cache[key] = {"error": f"{exc.__class__.__name__}: {exc}"}
        return self._cache[key]

    def worst_flags(self, limit: int = 20) -> list[Flag]:
        """FAIL before WARN; within a severity the codes take turns (so one code with hundreds of
        flags cannot hide another) and each feature appears once per code, lowest k first."""
        out: list[Flag] = []
        for sev in (Severity.FAIL, Severity.WARN):
            by_code: dict[str, list[Flag]] = {}
            for f in self.plan.flags:
                if f.severity == sev:
                    by_code.setdefault(f.code, []).append(f)
            queues = []
            for code in sorted(by_code):
                seen, q = set(), []
                for f in sorted(by_code[code], key=lambda f: (f.k if f.k is not None else -1)):
                    key = f.feature_id or (tuple(f.feature_ids) if f.feature_ids else f.message)
                    if key in seen:
                        continue
                    seen.add(key)
                    q.append(f)
                queues.append(q)
            i = 0
            while len(out) < limit and any(i < len(q) for q in queues):
                for q in queues:
                    if i < len(q) and len(out) < limit:
                        out.append(q[i])
                i += 1
        return out

    def summary(self, print_time: bool = True) -> dict:
        """JSON-able verdict block — the schema the console and the app display. Keys are stable.  ``print_time``
        False: the "print_time" key is None (its estimate not computed)."""
        p, plan = self.plan.profile, self.plan
        oh = self.overhang
        below = [r for r in self.lean_report if p.below_critical(r.get("min_lean_deg", 90.0))]
        st = self.slice_stats or {}
        kept_a, drop_a = float(st.get("kept_area_mm2", 0.0)), float(st.get("dropped_area_mm2", 0.0))
        oh_block = None
        if oh is not None:
            oh_block = {
                "fraction_below": float(oh.fraction_below), "printable": bool(oh.printable),
                "critical_deg": float(oh.critical_deg), "fail_fraction": float(oh.fail_fraction),
                "worst_angle_deg": float(oh.worst_angle_deg), "verdict": oh.verdict,
                "summary": oh.summary(), "n_regions": int(getattr(oh, "n_regions", 0)),
                "regions": [{"id": r["id"], "area_fraction": round(float(r["area_fraction"]), 6),
                             "min_angle_deg": round(float(r["min_angle_deg"]), 2), "xy_um": _xy_um(r["xy_mm"]),
                             "z_range_um": [round(um(z), 1) for z in r["z_range_mm"]],
                             "n_faces": int(r["n_faces"])} for r in getattr(oh, "regions", [])[:5]],
                "worst": None}
            if getattr(oh, "worst_xyz_mm", None) is not None:
                wr = oh.worst_region or {}
                oh_block["worst"] = {"angle_deg": round(float(oh.worst_angle_deg), 2),
                                     "k": self._k_of_z(oh.worst_xyz_mm[2]),
                                     "z_um": round(um(oh.worst_xyz_mm[2]), 1),
                                     "face_xy_um": _xy_um(oh.worst_xyz_mm[:2]),
                                     "region": wr.get("id"), "region_xy_um": _xy_um(wr.get("xy_mm"))}
        sw = self.strut_width_mm or {}
        wider = sorted(((cid, w) for cid, w in sw.items() if w > 1.02 * p.droplet_mm), key=lambda t: t[0])
        nm = [d for _, d in self.near_miss]
        return {
            "name": plan.name,
            "source_stl": plan.source_stl,
            "scale_note": self.scale_note,
            "profile": record_dict({k: getattr(p, k) for k in (
                "nozzle_um", "arc_diameter_um", "layer_height_um", "min_trace_um", "critical_angle_deg",
                "clearance_um", "leaning_clearance_um", "scan_speed_mm_s", "focus_ratio",
                "surface_fail_fraction")}) | {"pillar_max_diam_um": round(um(p.pillar_max_diam_mm), 4)},
            "provenance": p.provenance_lines(),
            "layers": plan.n_layers,
            "columns": len(plan.columns),
            "paths": len(plan.paths),
            "predicted_features": plan.predicted_features(),
            "predicted_features_with_cal_box": plan.predicted_features(include_cal_box=True),
            "dropped_subtrace": sum(L.dropped_subtrace for L in plan.layers),
            "dropped_subtrace_area_mm2": drop_a,
            "kept_area_mm2": kept_a,
            "subtrace_area_fraction": (drop_a / (kept_a + drop_a)) if (kept_a + drop_a) > 0 else None,
            "open_contours": int(st.get("open_contours", 0)),
            "closed_subtrace_holes": int(st.get("closed_subtrace_holes", 0)),
            "closed_subtrace_hole_area_mm2": float(st.get("closed_subtrace_hole_area_mm2", 0.0)),
            # v0.6: thin-feature mode and what widening did (slicer.widen); the separate Z factor of a size-to-fit
            "thin_features": (self.widen or {}).get("mode", "drop"),
            "widened": {k: v for k, v in (self.widen or {}).items() if k != "mode"},
            "z_scale": self.z_scale,
            "compact_over_pillar_max": int(self.classify_counts.get("compact_over_pillar_max", 0)),
            "compact_over_pillar_max_diam_um": ([round(um(min(nm)), 1), round(um(max(nm)), 1)] if nm else None),
            "classify_counts": dict(self.classify_counts),
            "strut_width": {
                "point_drop_um": float(p.arc_diameter_um), "min_arc_radius_um": round(um(p.arc_r_mm), 4),
                "max_arc_radius_um": round(um(1.5 * p.droplet_mm), 4),
                "rule": ("one Arc per layer at the section centroid, ArcR = D/2 clamped to [droplet/2, 3 x droplet/2]; "
                         "a strut <= 1 droplet wide is a point drop"),
                "n_columns": len(sw), "n_wider_than_droplet": len(wider),
                "n_capped": sum(1 for c in plan.columns if sw.get(c.id, 0) > 1.02 * 2 * c.radius_mm),
                "columns": [{"id": c.id, "modelled_um": round(um(sw.get(c.id, 0.0)), 2),
                             "arc_radius_um": round(um(c.radius_mm), 2),
                             # v1.6: the printed width by the one drop model
                             "printed_um": round(um(2 * printed_arc_radius_for(plan.profile, c.radius_mm)), 2),
                             # v1.6: a column with a drop size per layer — its ArcR range and layers
                             **({"arc_radius_um_range": [round(um(min(c.radius_at(k) for k, _, _ in c.centers)), 2),
                                                         round(um(max(c.radius_at(k) for k, _, _ in c.centers)), 2)],
                                 "per_layer_radii": len(c.radii)} if getattr(c, "radii", None) else {})}
                            for c in plan.columns]},
            "overhang": oh_block,
            "lean": {
                # with a fitted growth range (or a growth margin): the growth the leans were judged at, in words
                "basis": (f"per-layer lean {p.lean_growth_text('pillar')}" if p.lean_growth_text("pillar") else
                          f"per-layer lean from the user's layer-height estimate {p.layer_height_um:g} µm [ASSUMED]"),
                "n_columns": len(self.lean_report),
                "n_below_critical": len(below),
                "worst": sorted(below, key=lambda r: r.get("min_lean_deg", 90.0))[:10],
                "columns": list(self.lean_report),
            },
            "support": None if self.support is None else self.support.as_dict(),
            "flag_counts": summarize(plan.flags),
            "worst_flags": [{
                "severity": f.severity.value, "code": f.code, "k": f.k,
                "xy_um": _xy_um(f.xy_mm),
                "feature_ids": list(f.feature_ids) or ([f.feature_id] if f.feature_id else []),
                "message": f.message} for f in self.worst_flags()],
            "repairs": list(self.repairs),
            "notes": list(self.notes),
            "mesh": dict(self.mesh_report),
            "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
            "work": self.work.as_dict(),
            # v0.3: per-layer printability over the FULL slice (layer_status / failure_ranges)
            "layer_status_counts": self.layer_status_counts(),
            "failure_ranges": [{"k0": r.k0, "k1": r.k1, "z0_um": round(um(r.z0_mm), 3), "z1_um": round(um(r.z1_mm), 3),
                                "n_layers": r.n_layers, "severity": r.severity, "codes": list(r.codes)}
                               for r in self.failure_ranges("warn")],
            "workers": int(self.workers),
            # v0.4 (S5): deposited path length and the deposition time it implies (ours, [ASSUMED])
            "print_time": print_time_block(plan, self.travel()) if print_time else None,
            # v0.7: growth matching (slicer.growth) and the print order (lisp.order)
            "growth": plan.growth or {"applied": False},
            "order": getattr(plan, "order", "rows"),
            # v0.4.2: squared-off 3D edge fillets
            "fillets": [f.as_dict() for f in self.fillets],
        }

    def _status_layers(self) -> list:
        """The layers the status covers: the slice layers, or — a generated plan (pad / wall / pillars / coupon), which
        has no slice cross-sections — k = 0 … n_layers − 1 at z = k × layer height (v0.8 fix round:
        the summary of a generated plan counted no layers while the app showed its FAIL layers)."""
        if self.plan.layers:
            return self.plan.layers
        from types import SimpleNamespace
        dz = self.plan.profile.layer_height_mm
        return [SimpleNamespace(k=k, z_mm=k * dz) for k in range(int(self.plan.n_layers))]

    def _layer_ranks(self) -> tuple[np.ndarray, list[dict[str, int]], np.ndarray]:
        """(rank per layer 0 ok..3 fail, {code: rank} of the WARN/FAIL codes per layer, WARN/FAIL count).
        Cached while the flag list, the layers and the mesh are unchanged (v0.4)."""
        key = (id(self.plan.flags), len(self.plan.flags), len(self.plan.layers), int(self.plan.n_layers), id(self.mesh),
               id(self.overhang),
               OVERHANG_LAYER_SHARE, OVERHANG_LAYER_MAX_RANK)
        hit = self._cache.get("ranks")
        if hit is not None and hit[0] == key:
            return hit[1]
        out = self._layer_ranks_uncached()
        self._cache["ranks"] = (key, out)
        return out

    def _layer_ranks_uncached(self) -> tuple[np.ndarray, list[dict[str, int]], np.ndarray]:
        L = self._status_layers()
        n = len(L)
        rank = np.zeros(n, dtype=np.int8)
        codes: list[dict[str, int]] = [dict() for _ in range(n)]
        nfl = np.zeros(n, dtype=np.int64)
        for f in self.plan.flags:
            if f.code in STATUS_IGNORED_CODES or f.code == "OVERHANG":
                continue
            if f.k is None or not 0 <= int(f.k) < n:
                if f.code == CHECK_ERROR and f.severity == Severity.FAIL and n:
                    rank[:] = 3                             # v1.8 (E5): a check that raised — no layer was checked
                    for c in codes:
                        c[CHECK_ERROR] = 3
                    nfl += 1
                continue                                    # plan-wide flags (SUBTRACE, OPEN_MESH w/o k, DRIFT)
            k, r = int(f.k), _FLAG_RANK[f.severity]
            rank[k] = max(rank[k], r)
            if r >= 2:
                codes[k][f.code] = max(codes[k].get(f.code, 0), r)
                nfl[k] += 1
        oh = self.overhang
        if n and oh is not None and float(oh.fraction_below) > 0 and self.mesh is not None:
            r = 3 if float(oh.fraction_below) > float(oh.fail_fraction) else 2
            mask = np.asarray(oh.face_mask, dtype=bool)
            if mask.any() and len(mask) == len(self.mesh.faces):
                tz = np.asarray(self.mesh.vertices)[:, 2][np.asarray(self.mesh.faces)[mask]]
                dz = (L[1].z_mm - L[0].z_mm) if n > 1 else self.plan.profile.layer_height_mm
                z_start = L[0].z_mm - dz / 2.0
                # slab k = [z_start + k·dz, z_start + (k+1)·dz); a face [z_lo, z_hi] covers the slabs it enters
                # (a face ending exactly on a slab boundary does not reach the slab above; a flat face → its own
                # slab); `z_tol_layers` absorbs float32 rounding of STL z (P-F1: v0.2's 1e-6 of a layer put a face
                # top stored at 0.20000000298 mm into slab 100 at 2 µm layers)
                tol = float(self.z_tol_layers)
                zlo, zhi = (tz.min(axis=1) - z_start) / dz, (tz.max(axis=1) - z_start) / dz
                lo = np.floor(zlo + tol).astype(np.int64)
                hi = np.where(zhi - zlo > tol, np.ceil(zhi - tol) - 1, lo).astype(np.int64)
                hi = np.maximum(hi, lo)
                keep = (hi >= 0) & (lo <= n - 1)
                lo, hi = np.clip(lo[keep], 0, n - 1), np.clip(hi[keep], 0, n - 1)
                cover = np.zeros(n + 1, dtype=np.int64)
                np.add.at(cover, lo, 1)
                np.add.at(cover, hi + 1, -1)
                hit = np.nonzero(np.cumsum(cover[:-1]) > 0)[0]
                r_k = np.full(len(hit), r, dtype=np.int8)
                if OVERHANG_LAYER_SHARE is not None and len(hit) and OVERHANG_LAYER_MAX_RANK is not None:
                    # v0.4.1 [ASSUMED]: amber at most, and only where the slab's own share ≥ OVERHANG_LAYER_SHARE;
                    # the cross-section (SUPPORT) decides whether the layer FAILs on overhangs
                    share = self._overhang_slab_share(tz, mask, z_start, dz, n, tol)
                    hit = hit[share[hit] >= OVERHANG_LAYER_SHARE]
                    r_k = np.full(len(hit), min(r, int(OVERHANG_LAYER_MAX_RANK)), dtype=np.int8)
                elif r == 3 and OVERHANG_LAYER_SHARE is not None and len(hit):
                    # v0.4 (S2) [ASSUMED]: on a model that FAILs the mesh check (> 1 % of its surface), a layer is
                    # red only where its own failing faces are ≥ OVERHANG_LAYER_SHARE of that slab's surface
                    # (the model's 1 % applied per layer); the other layers the failing faces enter stay amber (WARN)
                    share = self._overhang_slab_share(tz, mask, z_start, dz, n, tol)
                    r_k = np.where(share[hit] >= OVERHANG_LAYER_SHARE, 3, 2).astype(np.int8)
                rank[hit] = np.maximum(rank[hit], r_k)
                nfl[hit] += 1
                for k, rr in zip(hit, r_k):
                    codes[k]["OVERHANG"] = max(codes[k].get("OVERHANG", 0), int(rr))
        return rank, codes, nfl

    def _overhang_slab_share(self, tz_fail, mask, z_start: float, dz: float, n: int, tol: float) -> np.ndarray:
        """Per layer slab: area of the mesh faces below critical in the slab / area of all faces in the slab.
        Each face's area is spread over the slabs its z-range spans in proportion to the overlap (a flat face →
        its own slab), via prefix sums (ours, v0.4)."""
        V = np.asarray(self.mesh.vertices)
        F = np.asarray(self.mesh.faces)
        tri = V[F]
        area = np.asarray(self.mesh.area_faces, dtype=float)

        def per_slab(zz: np.ndarray, a: np.ndarray) -> np.ndarray:
            lo, hi = (zz.min(axis=1) - z_start) / dz, (zz.max(axis=1) - z_start) / dz
            out = np.zeros(n)
            flat = hi - lo <= tol
            kf = np.clip(np.floor(lo[flat] + tol).astype(np.int64), 0, n - 1)
            np.add.at(out, kf, a[flat])
            lo, hi, a = lo[~flat], hi[~flat], a[~flat]
            if len(a):
                dens = a / (hi - lo)
                x = np.arange(n + 1, dtype=float)

                def ramp(t: np.ndarray) -> np.ndarray:        # Σ dens·max(0, x − t) at every boundary x
                    o = np.argsort(t)
                    ts, ds = t[o], dens[o]
                    c1, c2 = np.concatenate([[0.0], np.cumsum(ds)]), np.concatenate([[0.0], np.cumsum(ds * ts)])
                    j = np.searchsorted(ts, x, side="left")
                    return x * c1[j] - c2[j]
                Fx = ramp(lo) - ramp(hi)
                out += np.diff(Fx)
            return out
        tot = per_slab(tri[:, :, 2], area)
        bad = per_slab(tz_fail, area[np.asarray(mask, dtype=bool)])
        return bad / np.maximum(tot, 1e-300)

    def layer_status(self) -> list[LayerStatus]:
        """One `LayerStatus` per layer of the FULL slice (v0.3, P5): the worst flag on the layer.

        A flag counts on its own `k` (ANGLE / OVERLAP at the upper layer of the step, SUPPORT, CLEARANCE at
        the first layer of the pair or run, CONVERGE at the first layer below clearance, SKELETON, …).  The
        mesh OVERHANG flag is spread over the layers its failing faces span (face z-range → layer slabs
        [z_k − dz/2, z_k + dz/2)) where the slab's own failing share is ≥ OVERHANG_LAYER_SHARE, and is capped
        there at WARN (OVERHANG_LAYER_MAX_RANK, v0.4.1): the mesh check alone never makes a layer FAIL — the
        cross-section (SUPPORT) decides that.
        Per-layer bookkeeping INFO (LAYER, CLASSIFY) and flags without a layer (SUBTRACE, DRIFT) are not
        counted.  `codes` = the distinct WARN/FAIL codes (FAIL first); `n_flags` = WARN/FAIL flags on the
        layer (OVERHANG counts once per layer)."""
        rank, codes, nfl = self._layer_ranks()
        return [LayerStatus(k=L.k, z_mm=float(L.z_mm), severity=_RANK_SEV[int(rank[i])],
                            codes=_code_order(codes[i]), n_flags=int(nfl[i]))
                for i, L in enumerate(self._status_layers())]

    def failure_ranges(self, min_severity: str = "warn") -> list[FailureRange]:
        """Runs of consecutive layers whose status is at least `min_severity` ("info" | "warn" | "fail"),
        merged; severity = the worst in the run, codes = the union (FAIL first), z = the layers' slice z."""
        if min_severity not in _SEV_RANK or min_severity == "ok":
            raise ValueError(f"min_severity must be 'info', 'warn' or 'fail' (got {min_severity!r})")
        lim = _SEV_RANK[min_severity]
        rank, codes, _ = self._layer_ranks()
        L = self._status_layers()
        out: list[FailureRange] = []
        i, n = 0, len(L)
        while i < n:
            if rank[i] < lim:
                i += 1
                continue
            j = i
            while j + 1 < n and rank[j + 1] >= lim:
                j += 1
            merged: dict[str, int] = {}
            for c in codes[i:j + 1]:
                for code, r in c.items():
                    merged[code] = max(merged.get(code, 0), r)
            out.append(FailureRange(k0=L[i].k, k1=L[j].k, z0_mm=float(L[i].z_mm), z1_mm=float(L[j].z_mm),
                                    severity=_RANK_SEV[int(rank[i:j + 1].max())], codes=_code_order(merged),
                                    n_layers=j - i + 1))
            i = j + 1
        return out

    def layer_status_counts(self) -> dict[str, int]:
        rank, _, _ = self._layer_ranks()
        cnt = np.bincount(rank.astype(np.int64), minlength=4) if len(rank) else np.zeros(4, dtype=np.int64)
        return {name: int(cnt[r]) for name, r in _SEV_RANK.items()}

    # ------------------------------------------------------------------ #
    # v0.4: cross-sections and per-layer explanations (contract: ajslice/explain.py)
    # ------------------------------------------------------------------ #
    def _layer_index(self) -> dict[int, int]:
        idx = self._cache.get("kidx")
        if idx is None or len(idx) != len(self.plan.layers):
            idx = {L.k: i for i, L in enumerate(self.plan.layers)}
            self._cache["kidx"] = idx
        return idx

    def section(self, k: int):
        """Layer k's cross-section: the shapely union of its DESIGN polygons (the sliced contours that survived the
        min-trace filter), None when the layer is empty or k is not a layer (v0.4 contract)."""
        i = self._layer_index().get(int(k))
        if i is None:
            return None
        sec = self._cache.setdefault("sections", {})
        if int(k) not in sec:
            polys = self.plan.layers[i].polygons
            g = None
            if polys:
                import shapely
                g = shapely.union_all(list(polys))
                g = None if g.is_empty else g
            sec[int(k)] = g
        return sec[int(k)]

    def _slab_shares(self) -> Optional[np.ndarray]:
        """Per-layer share of the mesh surface below critical (v0.4; None without an overhang report)."""
        if "slab_share" in self._cache:
            return self._cache["slab_share"]
        out = None
        L, oh = self.plan.layers, self.overhang
        if L and oh is not None and self.mesh is not None and float(oh.fraction_below) > 0:
            mask = np.asarray(oh.face_mask, dtype=bool)
            if mask.any() and len(mask) == len(self.mesh.faces):
                n = len(L)
                dz = (L[1].z_mm - L[0].z_mm) if n > 1 else self.plan.profile.layer_height_mm
                tz = np.asarray(self.mesh.vertices)[:, 2][np.asarray(self.mesh.faces)[mask]]
                out = self._overhang_slab_share(tz, mask, L[0].z_mm - dz / 2.0, dz, n, float(self.z_tol_layers))
        self._cache["slab_share"] = out
        return out

    def explain_layer(self, k: int):
        """`explain.LayerExplain` for layer k: severity and codes exactly as `layer_status()[k]`, the cross-sections
        of layers k and k−1, the overhang spots that SUPPORT flagged (protrusion, slope, edge, area, polygon), the
        allowed step, and 1–3 plain sentences (`text`) plus one line per other flag (`other`).  IndexError for a k
        that is not a layer."""
        from .explain import LayerExplain
        idx = self._layer_index()
        if int(k) not in idx:
            raise IndexError(f"layer {k} is not in this slice (0–{len(self.plan.layers) - 1})")
        k = int(k)
        i = idx[k]
        L = self.plan.layers
        p = self.plan.profile
        st = self.layer_status()[i]
        dz = (L[i].z_mm - L[i - 1].z_mm) if i > 0 else (
            (L[1].z_mm - L[0].z_mm) if len(L) > 1 else p.layer_height_mm)
        tanc = math.tan(math.radians(p.critical_angle_deg)) if 0 < p.critical_angle_deg < 90 else math.inf
        allowed = p.lean_dz_mm(dz, None) / tanc if dz > 0 else 0.0     # SUPPORT's step (at its growth)
        rec = None if self.support is None else self.support.layers.get(k)
        spots = list(rec.spots) if rec is not None else []
        ex = LayerExplain(k=k, z_mm=float(L[i].z_mm), severity=st.severity, codes=tuple(st.codes),
                          section=self.section(k), below=self.section(k - 1) if i > 0 else None, spots=spots,
                          allowed_step_um=allowed * 1000.0, layer_height_um=dz * 1000.0,
                          overhang_edge_fraction=float(rec.edge_fraction) if rec is not None else 0.0)
        ex.other = self._explain_other(k, i, dz, allowed)
        ex.text = self._explain_text(k, i, dz, allowed, rec, ex)
        return ex

    def _explain_text(self, k: int, i: int, dz: float, allowed: float, rec, ex) -> str:
        p = self.plan.profile
        crit = p.critical_angle_deg
        lim = f"the limit is {crit:g}° = {allowed * 1000:.2f} µm per {dz * 1000:g} µm layer [ASSUMED layer height]"
        if p.lean_growth_text(None):                     # a fitted growth range: the step is taken at its low end
            lim += f" ({p.lean_growth_text(None)})"
        noise = ""
        n_noise = rec.n_noise if rec is not None else 0
        if n_noise:
            noise = (f" {n_noise} facet-sized sliver(s) (< {0.5 * p.arc_diameter_um:g} µm of edge, tessellation noise) "
                     "were ignored.")
        if rec is not None and rec.spots:
            s0, kind, sev = rec.spots[0], rec.spot_kind[0], rec.spot_severity[0]
            # v0.4.1: "near" = where the spot reaches farthest (its centroid can be the middle of the part when the
            # spot is a whole rim, e.g. a widening foot)
            wx, wy = (rec.spot_where[0] if rec.spot_where and rec.spot_where[0] is not None else s0.xy_mm)
            x, y = float(wx) * 1000, float(wy) * 1000
            more = len(rec.spots) - 1
            bits = ([f"{more} more spot(s) on this layer"] if more else []) + (
                [f"{n_noise} facet-sized sliver(s) (< {0.5 * p.arc_diameter_um:g} µm of edge, tessellation noise) "
                 "ignored"] if n_noise else [])
            tail = (" " + "; ".join(bits) + ".") if bits else ""
            tail = tail[:2].upper() + tail[2:] if tail else tail
            # v0.4.1: when another check makes the layer worse than SUPPORT does, say that FIRST
            lead = ""
            sup_rank = _SEV_RANK.get(rec.severity, 0)
            if _SEV_RANK.get(ex.severity, 0) > max(sup_rank, 1) and ex.other:
                why = ex.other[0].split(" ", 1)[1] if ex.other[0].startswith(("FAIL ", "WARN ", "INFO ")) else \
                    ex.other[0]
                lead = f"Layer {k} is {ex.severity.upper()} because of {why} "
            if kind == "floating" and rec.below_empty:
                return lead + (f"Layer {k} has material ({s0.area_um2:.0f} µm² around ({x:.0f}, {y:.0f}) µm) where layer {k - 1} "
                        f"has nothing: it would be deposited in mid-air.{tail}")
            if kind == "floating":
                return lead + (f"Part of layer {k} ({s0.area_um2:.0f} µm² around ({x:.0f}, {y:.0f}) µm) has nothing within "
                        f"{allowed * 1000:.2f} µm below it on layer {k - 1} — it starts in mid-air, up to "
                        f"{s0.protrusion_um:.1f} µm from layer {k - 1}'s section; {lim}.{tail}")
            if kind == "overlap":
                return lead + (f"Layer {k}'s outline steps up to {s0.protrusion_um:.2f} µm beyond layer {k - 1} near ({x:.0f}, "
                        f"{y:.0f}) µm — more than half the {p.arc_diameter_um:g} µm droplet, so the beads overlap < 50 % "
                        f"(a {s0.slope_deg:.0f}° slope is within the {crit:g}° limit).{tail}")
            win = rec.spot_window[0] if getattr(rec, "spot_window", None) else None
            if kind == "jut":
                # v1.6.0 (D5, 2026-11-10): past one step in one layer, within the angle over its
                # triangle — a warning, not a failure
                from .slicer.support import _ledge_text
                jw = (getattr(rec, "spot_jut_window", None) or [None])[0]
                tri = ""
                if jw is not None:
                    w_, pw, sw = jw
                    tri = (f"; over the last {w_} layers the outline moved {pw:.2f} µm out for {w_ * dz * 1000:g} µm "
                           f"of height ({sw:.0f}°, within the {crit:g}° limit)")
                return lead + (f"Layer {k} juts {s0.protrusion_um:.2f} µm beyond layer {k - 1} in one layer near "
                               f"({x:.0f}, {y:.0f}) µm, past the {allowed * 1000:.2f} µm the angle allows but within "
                               f"{_ledge_text(p, allowed * 1000)}{tri}. A warning, not a failure: watch this edge in "
                               f"the print.{tail}")
            if kind == "flat":
                # v0.4.2: a straight 90° jut / bridge / ceiling — an immediate failure
                ceiling = getattr(s0, "ajslice_ceiling", None)        # 1.8 (F3): a fact of the check, not words
                if ceiling == "open":                 # RULES B-6: no support tree under a ceiling over open space
                    from .slicer.support import OPEN_CEILING_WAYS
                    how = (" It is a ceiling over open space (the space under it reaches the outside of the part), "
                           f"and it gets no support built under it: {OPEN_CEILING_WAYS}.")
                elif ceiling == "sealed":             # a pointed top keeps a sealed hollow
                    how = (" It is the ceiling of a sealed hollow: it needs a support built into the part (straight or "
                           "angled, not removable) or a geometry change — a top that closes in within the "
                           f"{crit:g}° angle, like /\\, keeps the hollow.")
                else:
                    how = (" It needs a support built into the part (straight or angled, not removable) or a geometry "
                           "change.")
                return lead + (f"Layer {k} juts out {s0.protrusion_um:.2f} µm beyond layer {k - 1} in one layer, along "
                               f"{s0.edge_len_um:.0f} µm of its edge near ({x:.0f}, {y:.0f}) µm — a flat overhang with "
                               f"nothing below it.{how}{tail}")
            if win is not None:
                w_, pw, sw = win
                return lead + (f"Layer {k}'s outline leans out near ({x:.0f}, {y:.0f}) µm: over the last {w_} layers it "
                               f"moved {pw:.2f} µm out for {w_ * dz * 1000:g} µm of height — a {sw:.0f}° build, below the "
                               f"{crit:g}° critical angle ({s0.protrusion_um:.2f} µm in this layer; {lim}).{tail}")
            frac = rec.fail_edge_fraction if sev == "fail" else rec.edge_fraction
            first = (f"Layer {k}'s outline sticks out up to {s0.protrusion_um:.2f} µm beyond layer {k - 1} along "
                     f"{s0.edge_len_um:.0f} µm of its edge near ({x:.0f}, {y:.0f}) µm (a {s0.slope_deg:.0f}° slope; {lim}).")
            second = (f" That is below the critical angle ({frac:.1%} of the layer's outline): an angled build that "
                      "needs a steeper angle, a support built into the part or a geometry change.")
            return lead + first + second + tail
        if i == 0:
            base = f"Layer {k} sits on the substrate."
        else:
            base = (f"Layer {k}'s cross-section stays within {allowed * 1000:.2f} µm of layer {k - 1}'s everywhere "
                    f"({crit:g}° at the {dz * 1000:g} µm [ASSUMED] layer height): supported.")
        if ex.severity == "info" and ex.other:                 # v0.4.2: e.g. a squared-off edge fillet
            why = ex.other[0].split(" ", 1)[1] if ex.other[0].startswith(("FAIL ", "WARN ", "INFO ")) else ex.other[0]
            return f"{base} INFO — {why}{noise}"
        if ex.severity in ("warn", "fail") and ex.other:
            why = ex.other[0].split(" ", 1)[1] if ex.other[0].startswith(("FAIL ", "WARN ", "INFO ")) else ex.other[0]
            if i == 0:
                return f"{base} It is {ex.severity.upper()} because of {why}{noise}"
            if ex.section is None:                              # v0.4.2: nothing left to print on this layer
                return f"Layer {k} is {ex.severity.upper()} because of {why}{noise}"
            return (f"Layer {k} is {ex.severity.upper()} because of {why} Its cross-section stays within "
                    f"{allowed * 1000:.2f} µm of layer {k - 1}'s (no SUPPORT overhang).{noise}")
        return base + noise

    def _explain_other(self, k: int, i: int, dz: float, allowed: float) -> list[str]:
        p = self.plan.profile
        crit = p.critical_angle_deg
        out: list[str] = []
        cols = {c.id: c for c in self.plan.columns}
        flags = [f for f in self.plan.flags if f.k == k and f.code not in STATUS_IGNORED_CODES
                 and f.code not in ("SUPPORT", "OVERHANG")]
        flags.sort(key=lambda f: (_SEV_ORDER.get(f.severity, 3), f.code))
        for f in flags:
            tag = f.severity.value.upper()
            # 1.8: an ANGLE warning (the band of RULES P-4) is told by its own message below
            if f.code == "ANGLE" and f.severity == Severity.FAIL and f.feature_id in cols:
                c = cols[f.feature_id]
                cur, prev = c.center_at(k), None
                for kk, x, y in c.centers:
                    if kk < k:
                        prev = (kk, x, y)
                if cur is not None and prev is not None:
                    step = math.hypot(cur[0] - prev[1], cur[1] - prev[2])
                    dzc = (k - prev[0]) * dz
                    ang = math.degrees(math.atan2(dzc, step)) if step > 0 else 90.0
                    out.append(f"{tag} ANGLE: column {c.id} leans {ang:.1f}° from the substrate here — its drop moves "
                               f"{step * 1000:.2f} µm from layer {prev[0]} (the limit is {crit:g}° = "
                               f"{allowed * 1000 * (k - prev[0]):.2f} µm at the {dz * 1000:g} µm [ASSUMED] layer height).")
                    continue
            out.append(f"{tag} {f.code}: {_K_PREFIX.sub('', f.message, count=1)}")
        st = self.layer_status()[i]
        if "OVERHANG" in st.codes and self.overhang is not None:
            oh = self.overhang
            sh = self._slab_shares()
            share = "" if sh is None else (f"{float(sh[i]):.1%}" if float(sh[i]) >= 0.001 else "< 0.1 %") + \
                " of this layer's mesh surface"
            red = st.codes and _code_rank(self, i, "OVERHANG") == 3
            out.append(f"{'FAIL' if red else 'WARN'} OVERHANG: "
                       + (f"{share} faces down" if share else "mesh faces in this layer face down")
                       + f" at less than {crit:g}° from the substrate (whole model {float(oh.fraction_below):.2%}; the "
                       f"mesh check FAILs above {float(oh.fail_fraction):.0%}"
                       + ((f"; per layer it marks amber at ≥ {OVERHANG_LAYER_SHARE:.0%} of the layer's own surface — "
                           "whether the layer fails is judged on its cross-section [ASSUMED]")
                          if (OVERHANG_LAYER_SHARE is not None and OVERHANG_LAYER_MAX_RANK is not None) else
                          (f"; a layer is red from it at ≥ {OVERHANG_LAYER_SHARE:.0%} of its own surface [ASSUMED]"
                           if OVERHANG_LAYER_SHARE is not None else "")) + ").")
        return out

    def _k_of_z(self, z_mm: float) -> Optional[int]:
        L = self.plan.layers
        if not L:
            return None
        dz = (L[1].z_mm - L[0].z_mm) if len(L) > 1 else self.plan.profile.layer_height_mm
        z_start = L[0].z_mm - dz / 2.0
        return int(min(max(math.floor((z_mm - z_start) / dz), 0), len(L) - 1))


_K_PREFIX = re.compile(r"^k=\d+:\s*")      # v0.4.2: "k=12: …" → "…" inside a layer's own explanation


def _code_rank(res: SliceResult, i: int, code: str) -> int:
    """Rank (2 warn, 3 fail) of `code` on layer index i as `layer_status` counts it (0 when absent)."""
    _, codes, _ = res._layer_ranks()
    return int(codes[i].get(code, 0))


# --------------------------------------------------------------------------- #
# v0.4 (S5): deposited path length and deposition time (ours)
# --------------------------------------------------------------------------- #
PRINT_TIME_BASIS = ("deposited path length (pillar arcs + polylines, bulges as arcs) x passes / scan speed; shutter "
                    "open/close cycles, travel moves and Z moves ignored [ASSUMED] (ours)")
#: v0.7: the total (`total_seconds` / `total_text`) adds the travel between features at the rapid speed (
#: 12 mm/s; straight moves, no acceleration) and the shutter cycles when their time is known (`shutter_cycle_s`)
PRINT_TIME_TOTAL_BASIS = ("deposition (above) + travel between features in print order at the rapid speed (straight "
                          "moves, no acceleration) + shutter cycles x shutter_cycle_s when known; Z moves ignored "
                          "[ASSUMED] (ours)")


def _path_lengths(plan: BuildPlan) -> list:
    """`slicer.support.path_length_mm` of every path of the plan, in plan order — measured once and kept on the plan
    (``_length_cache``, a lazy cache) while its paths are the same objects with the same vertex and bulge lists (each
    kept by reference, so no id is reused) of the same lengths and the same `closed`.  A slice asks for the print time
    four times (its summary three times, the .lsp header once); the lengths are the same numbers each time."""
    from .slicer.support import path_length_mm
    paths = plan.paths
    hit = plan.__dict__.get("_length_cache")
    if hit is not None:
        refs, lens = hit
        if len(refs) == len(paths) and all(
                r[0] is f and r[1] is f.vertices and r[2] is f.bulges and r[3] == len(f.vertices)
                and r[4] == len(f.bulges) and r[5] == f.closed for r, f in zip(refs, paths)):
            return lens
    lens = [path_length_mm(f) for f in paths]
    plan.__dict__["_length_cache"] = (tuple((f, f.vertices, f.bulges, len(f.vertices), len(f.bulges), f.closed)
                                            for f in paths), lens)
    return lens


def deposit_length_mm(plan: BuildPlan, band=None) -> dict:
    """Arc, polyline and total deposited length of a plan (mm; total × passes), geometry only (no CALIB_BOX).
    v0.7: growth-matched extra drops and path repeats count; `band` = one band file's layers (its arc taper).
    The path lengths come from `_path_lengths` and are summed in plan order as before."""
    sweep = math.radians(plan.profile.arc_sweep_deg)
    if band is None:
        # v1.6: a column with per-layer radii sums its drops layer by layer
        arcs = float(sum((c.radius_mm * sweep * c.n_drops) if not getattr(c, "radii", None) else
                         sum(c.radius_at(k) * sweep * c.drops_at(k) for (k, _, _) in c.centers)
                         for c in plan.columns))
        lines = float(sum(_path_lengths(plan)))
    else:
        from .lisp.emit import arc_radius_mm
        k0, k1 = band.k_start, band.k_end
        arcs = float(sum(arc_radius_mm(plan, c, band, k) * sweep * max(0, 1 + int(c.extra_drops.get(k, 0)))
                         for c in plan.columns for (k, _, _) in c.centers if k0 <= k < k1))
        lines = float(sum(n for f, n in zip(plan.paths, _path_lengths(plan)) if k0 <= f.k < k1))
    ref = getattr(plan, "reference_set", None)
    if ref is not None:                          # the reference set prints with the file (ajslice.refset)
        ra, rl = ref.deposit_mm(plan, band)
        arcs += ra
        lines += rl
    passes = max(1, int(plan.passes))
    return {"arc_mm": arcs, "polyline_mm": lines, "passes": passes, "total_mm": (arcs + lines) * passes}


def print_time_block(plan: BuildPlan, travel: Optional[dict] = None) -> dict:
    """summary()["print_time"]: length and the deposition time at the profile's scan speed (S5, ours).  v0.7: with
    `travel` (lisp.order.plan_travel) also the travel at the rapid speed and the shutter cycles (their time when the
    profile knows it) — ``total_seconds``."""
    L = deposit_length_mm(plan)
    v = float(plan.profile.scan_speed_mm_s)
    lead = float((travel or {}).get("lead_in_mm") or 0.0)     # lead-ins print their stretch twice (lisp.order)
    sec = (L["total_mm"] + lead) / v if v > 0 else None
    out = {"path_length_mm": round(L["total_mm"], 6), "arc_length_mm": round(L["arc_mm"], 6),
           "polyline_length_mm": round(L["polyline_mm"], 6), "passes": L["passes"], "scan_speed_mm_s": v,
           "seconds": None if sec is None else round(sec, 3), "hours": None if sec is None else round(sec / 3600.0, 6),
           "text": None if sec is None else f"~{_fmt_h(sec)} of deposition ({L['total_mm']:,.1f} mm of path at "
                                           f"{v:g} mm/s) [ASSUMED]",
           "basis": PRINT_TIME_BASIS}
    if lead > 0.0:
        out["lead_in_mm"] = round(lead, 6)
        if sec is not None:
            out["text"] = (f"~{_fmt_h(sec)} of deposition ({L['total_mm']:,.1f} mm of path + {lead:,.3f} mm of "
                           f"lead-in at {v:g} mm/s) [ASSUMED]")
    if travel and travel.get("travel_mm") is not None and getattr(plan, "reference_set", None) is not None:
        from .refset import file_travel                # the travel with the reference set printed on every layer
        tr = round(file_travel(plan) * max(1, int(plan.passes)), 3)
        vr = float(travel.get("rapid_speed_mm_s") or 0)
        travel = dict(travel, travel_mm=tr, travel_s=round(tr / vr, 2) if vr > 0 else None)
    if travel and travel.get("travel_mm") is not None:
        n = plan.predicted_features()
        sc = getattr(plan.profile, "shutter_cycle_s", None)
        t_tr = travel.get("travel_s") or 0.0
        t_sh = n * sc if sc else 0.0
        tot = (sec or 0.0) + t_tr + t_sh
        out.update({"basis_total": PRINT_TIME_TOTAL_BASIS,
                    "order": travel.get("order"), "travel_mm": travel.get("travel_mm"),
                    "rapid_speed_mm_s": travel.get("rapid_speed_mm_s"), "travel_seconds": t_tr,
                    "shutter_cycles": n, "shutter_cycle_s": sc, "shutter_seconds": t_sh if sc else None,
                    "total_seconds": round(tot, 3),
                    "total_text": (f"~{_fmt_h(tot)} (deposition {_fmt_h(sec or 0.0)} + travel {_fmt_h(t_tr)} at "
                                   f"{travel.get('rapid_speed_mm_s'):g} mm/s"
                                   + (f" + {n:,} shutter cycles {_fmt_h(t_sh)})" if sc else
                                      f"; {n:,} shutter cycles not timed)"))})
    return out


def _clr_um(plan) -> str:
    """The path clearance the gap check used, for the ASCII .lsp header ('75 um' / '133 um at 120 layers')."""
    from .rules.constraints import by_layer_clearance, path_clearance_mm
    p = plan.profile
    c = path_clearance_mm(plan) * 1000.0
    if by_layer_clearance(plan):                 # switch on: read at each layer's stack height
        return f"layer's own (by its stack height, up to {c:.0f} um at {plan.n_layers} layers)"
    return f"{p.clearance_um:g} um" if abs(c - p.clearance_um) < 1e-6 else f"{c:.0f} um (at {plan.n_layers} layers)"


def _fmt_h(sec: float) -> str:
    """Deposition time for people: 40 s / 12 min / 3.4 h / 52 h."""
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.0f} min"
    h = sec / 3600.0
    return f"{h:.1f} h" if h < 100 else f"{h:,.0f} h"


@dataclass
class PrintTimeEstimate:
    """Deposition time of a model at one scale, estimated from sampled layers WITHOUT a full slice (S5; ours)."""
    scale: float
    n_layers: int
    length_mm: float
    seconds: Optional[float]
    sample_layers: int
    method: str = ""
    notes: list = field(default_factory=list)

    @property
    def hours(self) -> Optional[float]:
        return None if self.seconds is None else self.seconds / 3600.0

    def as_dict(self) -> dict:
        return {"scale": self.scale, "n_layers": self.n_layers, "length_mm": round(self.length_mm, 3),
                "seconds": None if self.seconds is None else round(self.seconds, 1),
                "hours": None if self.seconds is None else round(self.seconds / 3600.0, 3),
                "text": None if self.seconds is None else f"~{_fmt_h(self.seconds)}",
                "sample_layers": self.sample_layers, "method": self.method, "notes": list(self.notes)}


PRINT_TIME_SAMPLES = 20      # layers sampled by estimate_print_time (stratum midpoints)
_PT_CACHE: dict = {}


#: v0.6: "widen" — contours thinner than the min trace print as one trace (slicer.widen, the default);
#: "drop" — v0.1–v0.5: they are left out and counted (SUBTRACE / DROPPED)
THIN_MODES = ("widen", "drop")
KEEP_GAP_AREA_SHARE_TXT = "95 %"     # slicer.widen.KEEP_GAP_AREA_SHARE


def _thin_polys(polys, rec, thin: str, profile: ProcessProfile) -> list:
    """The polygons a plane prints in this thin-feature mode (estimates): the kept ones + the widened ones, with the
    overlapping footprints merged exactly as `slicer.widen.apply_widen` does (else a sub-trace lattice is estimated
    as thousands of features)."""
    if thin != "widen":
        return list(polys)
    from .slicer.widen import NOISE_SIDE_DROPLETS, _merge_overlapping
    noise = (profile.droplet_mm * NOISE_SIDE_DROPLETS) ** 2
    wide = [q for q in (rec or {}).get("dropped_polys") or [] if q.area >= noise]
    if not wide:
        return list(polys)
    k_out, w_out, merged, _, _ = _merge_overlapping(list(polys), wide, profile)
    return k_out + w_out + merged


def _length_model_mm(poly, profile: ProcessProfile) -> float:
    """Deposit length of one section without classifying it (estimate only, ours [ASSUMED]): a compact section ≤
    pillar_max → one 350° arc of ArcR = clamp(D/2, d/2, 3d/2); a wall (≤ 2 droplets wide) → its centreline ≈ half
    the outline; a thick wall (≤ 4 droplets) → rings at the fill pitch ≈ area / pitch; a fill → its outline +
    the raster inside it at the fill pitch (area of the inset / pitch)."""
    from .slicer.slice import is_thinner_than, polygon_mrr_dims
    d = profile.droplet_mm
    pitch = max(d * 0.5, 1e-4)
    A, P = float(poly.area), float(poly.length)
    short, long_ = polygon_mrr_dims(poly)
    D = 2.0 * math.sqrt(max(A, 0.0) / math.pi)
    from .slicer.classify import strut_arc_radius_mm, strut_max_width_mm
    if short > 0 and long_ / short <= 2.5 and D <= strut_max_width_mm(profile):     # v1.6 D1: the slicer's rule
        return 2.0 * math.pi * strut_arc_radius_mm(profile, D) * profile.arc_sweep_deg / 360.0
    if is_thinner_than(poly, 2.0 * d):
        return P / 2.0
    if is_thinner_than(poly, 4.0 * d):
        return A / pitch
    inner = poly.buffer(-pitch)
    return P + (float(inner.area) / pitch if not inner.is_empty else 0.0)


def estimate_print_time(mesh, profile: ProcessProfile, *, scale: Optional[float] = None,
                        target_height_mm: Optional[float] = None, sample_layers: int = PRINT_TIME_SAMPLES,
                        passes: int = 1, z_scale: Optional[float] = None, thin: str = "widen") -> PrintTimeEstimate:
    """Deposition time of `mesh` (as loaded) at a scale, from up to `sample_layers` layers at the midpoints of equal
    strata: each sampled layer is sliced (with the min-trace filter) and its sections measured with
    `_length_model_mm` (no classification, no SUPPORT) — mean length per layer × layers × passes / scan speed.
    Cheap (a few seconds even unscaled); within ~±30 % of the full slice's `summary()["print_time"]` on the five
    test models (docs/MODULE_A_NOTES.md v0.4) [ASSUMED].  It never classifies, so it does not count the v1.1 thin-wall
    traces (`slicer.widen.find_thin_walls`, which needs classify's paths): Benchy at 500 µm, +10.1 mm of the full
    slice's 494.8 mm (2 %; ours), while this estimate gives 598 mm there.  Pure function of its arguments (cached)."""
    from .io.stl import prepare_mesh
    from .slicer.slice import MeshArrays, layer_heights, section_planes
    f = _scale_factor(mesh, target_height_mm, scale)            # X / Y (and Z unless z_scale)
    fz = _scale_factor(mesh, target_height_mm, scale, z_scale)
    key = None
    try:
        key = (getattr(mesh, "identifier_hash", None) or id(mesh), float(f), float(fz), profile.arc_diameter_um,
               profile.layer_height_um, profile.min_trace_um, profile.scan_speed_mm_s, profile.pillar_max_diam_mm,
               profile.arc_sweep_deg, int(sample_layers), int(passes), thin)
        if key in _PT_CACHE:
            return _PT_CACHE[key]
    except Exception:
        key = None
    H = float(mesh.extents[2]) * fz
    dz = profile.layer_height_mm
    heights = layer_heights(0.0, H, dz, z_tol_layers(mesh, fz, dz)) if H > 0 else np.zeros(0)
    n = len(heights)
    method = (f"sampled {min(int(sample_layers), n)} of {n:,} layers: sections measured without classifying (arc / "
              f"centreline / rings / outline + raster at the fill pitch), x passes / {profile.scan_speed_mm_s:g} mm/s; "
              "shutter cycles ignored [ASSUMED] (ours)")
    if n == 0:
        est = PrintTimeEstimate(float(f), 0, 0.0, 0.0, 0, method)
    else:
        m, _ = prepare_mesh(mesh, scale=f, z_scale=None if fz == f else fz)
        arr = MeshArrays.of(m)
        m_s = max(1, min(int(sample_layers), n))
        pos = sorted({min(n - 1, int((i + 0.5) * n / m_s)) for i in range(m_s)})
        secs = section_planes(arr, heights[pos], 0, float(profile.min_trace_mm))
        per = [sum(_length_model_mm(q, profile) for q in _thin_polys(polys, rec, thin, profile))
               for polys, _, rec in secs]
        length = float(np.mean(per)) * n * max(1, int(passes)) if per else 0.0
        v = float(profile.scan_speed_mm_s)
        est = PrintTimeEstimate(float(f), n, length, length / v if v > 0 else None, len(pos), method)
    if key is not None:
        if len(_PT_CACHE) > 64:
            _PT_CACHE.clear()
        _PT_CACHE[key] = est
    return est


def _overhang_flag(res: SliceResult) -> Optional[Flag]:
    """OVERHANG: FAIL when the failing surface fraction > profile.surface_fail_fraction, WARN when > 0."""
    oh = res.overhang
    if oh is None or oh.fraction_below <= 0:
        return None
    sev = Severity.FAIL if oh.fraction_below > oh.fail_fraction else Severity.WARN
    k = res._k_of_z(oh.worst_xyz_mm[2]) if oh.worst_xyz_mm is not None else None
    wr = oh.worst_region or {}
    xy = wr.get("xy_mm") or (oh.worst_xyz_mm[:2] if oh.worst_xyz_mm is not None else None)
    msg = (f"mesh overhang: {oh.fraction_below:.2%} of the surface is below {oh.critical_deg:g}° from the substrate "
           f"(limit {oh.fail_fraction:.0%}); worst {oh.worst_angle_deg:.1f}° at z ≈ "
           f"{um(oh.worst_xyz_mm[2]):.1f} µm" + (f", region {wr['id']} ({wr['area_fraction']:.2%} of the surface)"
                                                 if wr else "") + f"; {oh.n_regions} failing region(s)")
    return Flag(sev, "OVERHANG", msg, k=k, xy_mm=None if xy is None else (float(xy[0]), float(xy[1])),
                feature_id=wr.get("id"))


def _open_mesh_flag(res: SliceResult) -> Optional[Flag]:
    """OPEN_MESH (fix round A4): slices with open contours = mesh regions missing from the plan.
    WARN; FAIL when the (non-empty) mesh yields 0 printable features."""
    st = res.slice_stats or {}
    n_open = int(st.get("open_contours", 0))
    if n_open <= 0:
        return None
    n_lay = int(st.get("layers_with_open_contours", 0))
    k0 = st.get("first_open_plane")
    zero = res.plan.predicted_features() == 0
    msg = (f"mesh not watertight after repair: {n_open} open contour(s) in {n_lay} layer(s)"
           + (f" (first at k={k0})" if k0 is not None else "")
           + " could not close into polygons — those regions are missing from the plan"
           + ("; the mesh yields 0 printable features" if zero else "")
           + " — fix the mesh (close its holes) and re-slice")
    return Flag(Severity.FAIL if zero else Severity.WARN, "OPEN_MESH", msg,
                k=None if k0 is None else int(k0))


#: Off by default (False = as always): the notes of a slice are made without the print-time estimate, which they do
#: not read (`ajslice.slicepair.without_print_time`; the notes, statuses, flags and plan are the same).
NOTES_SKIP_PRINT_TIME = contextvars.ContextVar("ajslice_notes_skip_print_time", default=False)


def _notes(res: SliceResult) -> list[str]:
    p, plan = res.plan.profile, res.plan
    s = res.summary(print_time=not NOTES_SKIP_PRINT_TIME.get())
    out: list[str] = []
    n_drop = s["dropped_subtrace"]
    frac = s["subtrace_area_fraction"]
    if n_drop:
        out.append(f"{n_drop} contour(s) narrower than the {p.min_trace_um:g} µm min trace were dropped"
                   + (f" ({frac:.1%} of the sliced contour area)" if frac is not None else ""))
    wd = s.get("widened") or {}
    if wd.get("features"):
        lw = p.line_width_mm * 1000.0
        wr = ""
        if wd.get("min_width_um") is not None:
            wr = (f" (≈{wd['min_width_um']:.0f} µm wide)" if wd["max_width_um"] - wd["min_width_um"] < 1.0 else
                  f" (≈{wd['min_width_um']:.0f}–{wd['max_width_um']:.0f} µm wide)")
        out.append(f"{wd['features']:,} contour(s) on {wd['layers']:,} layer(s) are narrower than the {p.min_trace_um:g} µm "
                   f"min trace{wr} and print as ONE {lw:g} µm trace along their centreline — widened, same layout "
                   "(`--thin drop` leaves them out instead)")
        if wd.get("unrecovered"):
            out.append(f"{wd['unrecovered']} narrow contour(s) could not be rebuilt for widening and are not printed "
                       "(SUBTRACE WARN on their layers)")
    if wd.get("thin_walls"):                     # v1.1: thin walls of wider sections
        lw = p.line_width_mm * 1000.0
        lo, hi = wd.get("thin_wall_min_width_um"), wd.get("thin_wall_max_width_um")
        wr = "" if lo is None else (f" (≈{lo:.0f} µm wide)" if hi - lo < 1.0 else f" (≈{lo:.0f}–{hi:.0f} µm wide)")
        if (res.widen or {}).get("mode", "widen") == "widen":
            out.append(f"{wd['thin_walls']:,} thin wall(s) of wider sections on {wd['thin_wall_layers']:,} layer(s) are "
                       f"narrower than the {lw:g} µm line{wr}: no fill or drop reaches them, so each prints as ONE "
                       f"{lw:g} µm trace along its middle ({wd['thin_wall_paths']:,} path(s)) — widened, same layout")
        else:
            out.append(f"{wd['thin_walls']:,} thin wall(s) of wider sections on {wd['thin_wall_layers']:,} layer(s) are "
                       f"narrower than the {lw:g} µm line{wr} and are SKIPPED — not printed (widening is off; "
                       "SUBTRACE WARN on their layers)")
    if wd.get("thin_walls_lost"):
        out.append(f"{wd['thin_walls_lost']:,} thin wall(s) of wider sections "
                   f"({wd.get('thin_walls_lost_area_mm2', 0.0) * 1e6:,.0f} µm²) have no centreline to trace and are not "
                   "printed (SUBTRACE WARN on their layers)")
    if wd.get("merged_features"):
        out.append(f"{wd['merged_features']:,} of the widened features sit closer together than their one-trace footprints "
                   f"and print merged into {wd.get('merged_regions', 0):,} region(s) — the pattern is not kept there "
                   "(GAP flags)")
    if wd.get("gaps_checked") or wd.get("merged_features"):
        if wd.get("gaps_closed") or wd.get("gaps_narrowed") or wd.get("merged_features"):
            kf, kfa = wd.get("keep_gaps_factor"), wd.get("keep_all_gaps_factor")
            out.append(f"GAP: of the {wd.get('gaps_checked', 0):,} gap(s) of the pattern checked, {wd.get('gaps_closed', 0):,} close "
                       f"({wd.get('gaps_printed_over', 0):,} of them narrower than the {p.min_trace_um:g} µm min trace, "
                       f"printed over) and {wd.get('gaps_narrowed', 0):,} narrow below the {p.clearance_um:g} µm clearance"
                       + (f", {wd['merged_features']:,} thin features merge" if wd.get("merged_features") else "")
                       + f", on {wd.get('layers_with_gap_changes', 0):,} layer(s) from k={wd.get('first_layer')}"
                       + (f" — ×{kf:.3g} this size keeps {KEEP_GAP_AREA_SHARE_TXT} of it apart / open"
                          + (f" (×{kfa:.3g} keeps every gap)" if kfa and kfa > kf * 1.0001 else "")
                          + " (est., ours)" if kf else ""))
        else:
            out.append(f"GAP: the {wd['gaps_checked']:,} gap(s) of the pattern checked stay open "
                       f"(≥ the {p.clearance_um:g} µm clearance, or as designed)")
    if s["closed_subtrace_holes"]:
        out.append(f"{s['closed_subtrace_holes']} hole(s) narrower than the {p.min_trace_um:g} µm min trace were "
                   f"printed over (filled: a {p.min_trace_um:g} µm trace cannot keep them open; "
                   f"{s['closed_subtrace_hole_area_mm2'] * 1e6:.1f} µm² in total) [ASSUMED]")
    if frac is not None and frac > SUBTRACE_HINT_FRACTION:
        out.append(f"more than {SUBTRACE_HINT_FRACTION:.0%} of the contour area is below the min trace — run "
                   "`min-scale` to find the smallest uniform scale at which ≥ 95 % survives")
    if s["predicted_features"] == 0:
        if plan.n_layers == 0:
            out.append("0 printable features: no layers were sliced")
        elif n_drop:
            out.append(f"0 printable features: every contour is narrower than the {p.min_trace_um:g} µm min trace "
                       f"({n_drop} dropped) — scale the model up (`min-scale`) or use a smaller droplet/nozzle")
        else:
            out.append("0 printable features: the slices contain no closed contours")
    if s["compact_over_pillar_max"]:
        lo, hi = s["compact_over_pillar_max_diam_um"]
        n_k = len({k for k, _ in res.near_miss})
        out.append(f"{s['compact_over_pillar_max']} compact contour(s) (un-tilted Ø {lo:g}–{hi:g} µm, in {n_k} "
                   f"layer(s)) were sliced as fill / thick wall, not pillars, only because they exceed "
                   f"pillar_max_diam {um(p.pillar_max_diam_mm):g} µm — raise --pillar-max "
                   f"(e.g. --pillar-max {math.ceil(hi) + 1}) if they were meant as pillars")
    if s["open_contours"]:
        out.append(f"{s['open_contours']} open contour(s) in "
                   f"{int(res.slice_stats.get('layers_with_open_contours', 0))} layer(s) could not close into "
                   "polygons — the mesh is not watertight there; those regions are missing from the plan")
    ncap = s["strut_width"]["n_capped"]
    if ncap:
        out.append(f"{ncap} strut column(s) are modelled wider than the 3 x droplet/2 arc-radius cap "
                   f"({1.5 * p.arc_diameter_um:g} µm); they print narrower than modelled — modelled vs printed width "
                   "in summary['strut_width'] and the STRUT_WIDTH INFO flags")
    if res.support is not None and (res.support.n_fail or res.support.n_warn or res.support.n_noise):
        d = res.support.as_dict()
        out.append(f"SUPPORT (R2): {res.support.n_fail} FAIL spot(s) on {d['layers_fail']} layer(s) and "
                   f"{res.support.n_warn} WARN spot(s) on {d['layers_warn']} layer(s) reach beyond the layer below by "
                   f"more than {res.support.limit_um} µm (dz/tan crit); {res.support.n_noise} facet-sized sliver(s) "
                   "ignored (tessellation slivers < droplet/2); judged on the cross-sections (v0.4); layer height is the user's "
                   "estimate [ASSUMED]")
    for f in res.fillets:                        # v0.4.2
        ks = f.layers
        out.append(f"{'bottom' if f.kind == 'bottom' else 'top'}-edge fillet / chamfer of the STL (≈{(f.z1_mm - f.z0_mm) * 1000:.1f} µm "
                   f"tall, ≈{f.width_mm * 1000:.0f} µm wide) squared off to a sharp edge on layers {min(ks)}–{max(ks)} "
                   "(3D edge fillets at this scale print as overhangs; `--keep-fillets` keeps them)")
    n_dfail = sum(1 for f in res.plan.flags if f.code == "DROPPED" and f.severity == Severity.FAIL)
    n_dwarn = sum(1 for f in res.plan.flags if f.code == "DROPPED" and f.severity == Severity.WARN)
    if n_dfail or n_dwarn:
        out.append(f"DROPPED: {n_dfail} layer(s) print nothing (everything on them is narrower than the "
                   f"{res.plan.profile.min_trace_um:g} µm min trace) and {n_dwarn} lose ≥ {DROPPED_LAYER_WARN_SHARE:.0%} of "
                   "their design — scale the model up (the suggested size / `min-scale`)")
    if "below z=0" in res.scale_note:
        out.append("the model extended below z = 0 and was lifted so its lowest point sits on the substrate")
    return out


def _check_inputs(mesh, target_height_mm: Optional[float], scale: Optional[float],
                  z_scale: Optional[float] = None, thin: str = "widen") -> None:
    """Fix round A4: what cannot be sliced is an error, not an empty .lsp (ValueError, one clear line)."""
    if mesh is None or len(getattr(mesh, "faces", [])) == 0:
        raise ValueError("empty mesh (no faces): nothing to slice — is the file a mesh (STL/PLY/OBJ) "
                         "with triangles?")
    for label, v, unit, f in (("target height", target_height_mm, "um", 1000.0), ("scale", scale, "", 1.0),
                              ("z scale", z_scale, "", 1.0)):
        if v is None:
            continue
        try:
            ok = math.isfinite(float(v)) and float(v) > 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            shown = f"{float(v) * f:g} {unit}".strip() if isinstance(v, (int, float)) else repr(v)
            raise ValueError(f"{label} must be a positive number (got {shown})")
    if target_height_mm is not None and scale is not None:
        raise ValueError("give a target height or a scale, not both")
    if z_scale is not None and target_height_mm is not None:
        raise ValueError("a separate Z scale goes with a scale (the size-to-fit box), not with a target height")
    if thin not in THIN_MODES:
        raise ValueError(f"thin must be one of {THIN_MODES} (got {thin!r})")


# --------------------------------------------------------------------------- #
# v0.3 P2: estimate before slicing, scale suggestion
# --------------------------------------------------------------------------- #
EST_BUDGET_S = 3.0           # [ASSUMED] (ours): seconds spent timing sample layers (after the first sample)
EST_MIN_SAMPLES = 3          # … but at least this many samples when they fit in the budget
EST_FULL_POLYS = 300         # a sample layer with ≤ this many contours …
EST_FULL_SIDE_DROPLETS = 300.0   # … and ≤ (300 droplets)² of contour area (81 mm² at 30 µm) is timed WHOLE
EST_MAX_SMALL = 24           # bigger layers: small contours (bbox ≤ window) timed per layer, the rest scale by count
EST_MAX_BIG = 4              # … large contours timed per layer, each clipped to one window; scale by area
EST_WINDOW_DROPLETS = 40.0   # window side = 40 droplets (1.2 mm at 30 µm) [ASSUMED]
EST_MIN_CPU_S = 0.25         # below this much sampled CPU time the (coarse on Windows) CPU clock is not used
# fixed costs per mesh face (ours, P1 on this 2-core container: repair 0.82 s for the 162,044-face open test
# plate; mesh_report 0.32 s for it) [ASSUMED elsewhere]
REPAIR_S_PER_FACE = 5.1e-6
REPORT_S_PER_FACE = 2.0e-6
# parallel model (ours, P4): pool start-up, and the speed-up per worker on the parallel stages [ASSUMED]
POOL_START_S = 2.0
PARALLEL_EFFICIENCY = 0.85


def _vdc_order(m: int) -> list[int]:
    """0..m−1 in van der Corput order (0, m/2, m/4, 3m/4, …): any prefix is spread over the height."""
    def vdc(i: int) -> float:
        x, den = 0.0, 1.0
        while i:
            den *= 2.0
            i, rem = divmod(i, 2)
            x += rem / den
        return x
    return sorted(range(m), key=lambda i: (vdc(i), i))


def z_tol_layers(mesh, factor: float, layer_height_mm: float) -> float:
    """The P-F1 z tolerance (in layers) for `mesh` AS LOADED scaled by `factor`: float32 rounding is relative to
    the stored coordinates, so the magnitude is the file's largest |z| × factor (`slicer.slice.z_tolerance_layers`)."""
    from .slicer.slice import z_tolerance_layers
    try:
        zmag = float(np.abs(np.asarray(mesh.bounds, dtype=float)[:, 2]).max()) * abs(float(factor))
    except Exception:
        zmag = 0.0
    return z_tolerance_layers(layer_height_mm, zmag)


def layer_count(mesh, profile: ProcessProfile, *, target_height_mm: Optional[float] = None,
                scale: Optional[float] = None, z_scale: Optional[float] = None) -> int:
    """Layers the pipeline will slice for `mesh` as loaded at this size (the same rule as `slice_mesh_obj`,
    `estimate_slice` and `suggest_scale`: floor(H / dz + tolerance), tolerance `z_tol_layers`)."""
    from .slicer.slice import layer_heights
    f = _scale_factor(mesh, target_height_mm, scale, z_scale)
    H = float(mesh.extents[2]) * f
    if not H > 0:
        return 0
    return len(layer_heights(0.0, H, profile.layer_height_mm, z_tol_layers(mesh, f, profile.layer_height_mm)))


def _scale_factor(mesh, target_height_mm: Optional[float], scale: Optional[float],
                  z_scale: Optional[float] = None) -> float:
    """The Z factor (= the uniform factor unless `z_scale` gives Z its own, v0.6)."""
    if z_scale is not None:
        return float(z_scale)
    if target_height_mm is not None:
        z = float(mesh.extents[2])
        return float(target_height_mm) / z if z > 0 else 1.0
    return 1.0 if scale is None else float(scale)


_clock = time.process_time   # the clock `_timed_pair` reads (process CPU seconds; see `_sample_costs`)


from shapely.errors import GEOSException as _GEOSException  # noqa: E402  (1.7a A12, row AB)


class ThinWallGeometryError(_GEOSException, ValueError):
    """1.7a: the geometry library failed in `slicer.widen.find_thin_walls`, after its own
    retry on the 0.1 µm grid (A2, A9).  A GEOS error, so the optimizer's design-level catch names that design a defect
    as before (A2); a ValueError, so a plain slice ends on one plain line (the CLI: exit 2) before anything is written."""


def _thin_walls(layers: list, paths: list, columns: list, profile: ProcessProfile, widen: bool) -> tuple:
    """`slicer.widen.find_thin_walls`, its geometry error said in plain words (`ThinWallGeometryError`)."""
    from .slicer.widen import find_thin_walls
    try:
        return find_thin_walls(layers, paths, columns, profile, widen=widen)
    except _GEOSException as exc:
        said = " ".join(str(exc).split()) or exc.__class__.__name__
        raise ThinWallGeometryError(
            f"the geometry library failed while the thin walls of wider sections were traced ({said}): a defect of "
            f"the slice, not a reason about the design; nothing was written") from exc


def _with_thin_walls(layers: list, cls, profile: ProcessProfile, thin: str) -> list:
    """classify's paths + the v1.1 thin-wall traces (`slicer.widen.find_thin_walls`), as `_classify_stage` adds them
    (estimates: the step is timed with classify, its traces are checked with the rest)."""
    from .slicer.widen import insert_by_layer
    tw, _ = _thin_walls(layers, list(cls.paths), list(cls.columns), profile, widen=(thin == "widen"))
    return insert_by_layer(list(cls.paths), tw) if tw else list(cls.paths)


def _timed_pair(layers, profile, window: float, thin: str = "widen") -> tuple[float, float, float, int]:
    """(classify, checks, support) seconds for a 2-layer mini plan, scaled up for sub-sampling, and the
    number of contours of the upper layer.  Small contours: ≤ EST_MAX_SMALL of them (evenly by index),
    scaled by count; large ones (bbox side > window): ≤ EST_MAX_BIG, each clipped to a window at its
    representative point, scaled by area.  The lower layer is clipped to the same windows.  v1.1: classify includes
    the thin-wall step and the checks its CLEARANCE check, as in the pipeline (`_with_thin_walls`).  More than two
    layers (the layers below k, for the SUPPORT check's window): a layer that is timed whole is timed with all of
    them, per layer (SUPPORT per checked layer); a sub-sampled one with its pair only."""
    import shapely as _sh
    from .model import SliceLayer
    from .slicer.classify import classify
    from .slicer.slice import clean_polygons
    from .slicer.support import check_support
    from .slicer.widen import thin_wall_clearance_flags
    lo_l, up_l = layers[-2], layers[-1]
    polys = list(up_l.polygons)
    if not polys:
        return 0.0, 0.0, 0.0, 0
    side = EST_FULL_SIDE_DROPLETS * profile.droplet_mm
    if len(polys) <= EST_FULL_POLYS and float(sum(q.area for q in polys)) <= side * side:
        # v0.3 P2: time the WHOLE pair — clipped sub-samples over-estimated classify 1.7–6× (window artefacts)
        nl = len(layers)
        t0 = _clock()
        cls = classify(list(layers), profile)
        paths = _with_thin_walls(list(layers), cls, profile, thin)
        t1 = _clock()
        plan = BuildPlan(name="estimate", profile=profile, layers=list(layers), columns=list(cls.columns),
                         paths=paths, cal_box_mm=None)
        run_all_checks(plan)
        thin_wall_clearance_flags(plan)
        t2 = _clock()
        check_support(plan)
        t3 = _clock()
        return (t1 - t0) / nl, (t2 - t1) / nl, (t3 - t2) / (nl - 1), len(polys)
    b = np.array([q.bounds for q in polys])
    side = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    big = np.nonzero(side > window)[0]
    small = np.nonzero(side <= window)[0]
    groups = []
    if len(small):
        pick = small[np.unique(np.linspace(0, len(small) - 1, min(EST_MAX_SMALL, len(small))).round().astype(int))]
        wins = [_sh.box(*polys[i].buffer(2 * profile.droplet_mm).bounds) for i in pick]
        groups.append((wins, len(small) / len(pick), None))
    if len(big):
        pick = big[np.unique(np.linspace(0, len(big) - 1, min(EST_MAX_BIG, len(big))).round().astype(int))]
        wins = []
        for i in pick:
            c = polys[i].representative_point()
            wins.append(_sh.box(c.x - window / 2, c.y - window / 2, c.x + window / 2, c.y + window / 2))
        a_all = float(sum(polys[i].area for i in big))
        groups.append((wins, None, a_all))
    t_c = t_k = t_s = 0.0
    for wins, count_factor, area_all in groups:
        def clip(L):
            out = []
            tree = _sh.STRtree(L.polygons) if L.polygons else None
            for w in wins:
                if tree is None:
                    break
                for j in tree.query(w, predicate="intersects"):
                    g = L.polygons[j]
                    out += clean_polygons([g if w.contains(g) else g.intersection(w)])
            return SliceLayer(k=L.k, z_mm=L.z_mm, polygons=out, dropped_subtrace=0)
        sub = [clip(lo_l), clip(up_l)]
        if not sub[1].polygons:
            continue
        f = count_factor if count_factor is not None else \
            (area_all / max(sum(q.area for q in sub[1].polygons), 1e-30))
        t0 = _clock()
        cls = classify(sub, profile)
        paths = _with_thin_walls(sub, cls, profile, thin)
        t1 = _clock()
        plan = BuildPlan(name="estimate", profile=profile, layers=sub, columns=list(cls.columns),
                         paths=paths, cal_box_mm=None)
        run_all_checks(plan)
        thin_wall_clearance_flags(plan)
        t2 = _clock()
        check_support(plan)
        t3 = _clock()
        t_c += (t1 - t0) / 2.0 * f          # classify / checks ran on 2 layers; SUPPORT checks the upper one
        t_k += (t2 - t1) / 2.0 * f
        t_s += (t3 - t2) * f
    return t_c, t_k, t_s, len(polys)


def _sample_costs(m, profile: ProcessProfile, heights: np.ndarray, sample_layers: int, budget_s: float,
                  min_samples: int, thin: str = "widen", progress=None, below: int = 1,
                  records: Optional[list] = None, cancel: Optional[CancelToken] = None,
                  max_share: Optional[float] = None) -> tuple[np.ndarray, int]:
    """Mean seconds per layer (slice, classify, checks, support) from up to `sample_layers` layers of the
    PREPARED mesh `m` (the midpoints of equal strata), timed in van der Corput order until `budget_s` is spent
    (≥ min_samples when they fit; never more than 2 × budget).  Each sample: slice layers k−1, k; classify, rule
    checks and the SUPPORT check of layer k on that 2-layer plan (huge layers sub-sampled: `_timed_pair`), timed
    in process CPU seconds (wall clock when the sampled CPU time is too small to resolve).  `below` > 1: layers
    k − below … k (the SUPPORT check's window below k).  `records`: (k, per-layer CPU and wall seconds) of each
    sample is appended.  `cancel` is checked before each sample (`progress.Cancelled`).  `max_share`: no further
    sample once the sampling has taken that share of the job's predicted wall seconds (its n layers at the
    samples' mean wall seconds per layer)."""
    from .model import SliceLayer
    from .slicer.slice import MeshArrays, section_planes
    n = len(heights)
    dz = profile.layer_height_mm
    arr = MeshArrays.of(m)            # once, as the real run does (per sample it doubled the slice estimate)
    window = EST_WINDOW_DROPLETS * profile.droplet_mm
    m_s = max(1, min(int(sample_layers), n))
    # the midpoint of each of m_s equal strata (not the end layers: the first layer is often a model's most
    # expensive — a base plate — yet stands for one layer; sampling it as 1/m of the job doubled the Eiffel estimate)
    pos = sorted({min(n - 1, int((i + 0.5) * n / m_s)) for i in range(m_s)})
    order = [pos[i] for i in _vdc_order(len(pos))]
    samples = {"cpu": [], "wall": []}
    t_start = time.perf_counter()
    for k in order:
        if cancel is not None:
            cancel.check()
        el = time.perf_counter() - t_start
        n_done = len(samples["cpu"])
        if n_done and ((el > budget_s and n_done >= min(min_samples, len(order))) or el > 2 * budget_s):
            break
        if n_done and max_share is not None and \
                el > max_share * n * float(np.sum(np.mean(samples["wall"], axis=0))):
            break
        if progress is not None:                       # v1.3: the share of the sampling done
            try:
                # the loop ends after ≈ budget_s (≥ min_samples) and by 2 × budget_s: time share of 2 × budget, capped
                progress(max(n_done / max(1, len(order)), min(0.95, el / max(2.0 * budget_s, 1e-9))),
                         f"Timing sample layer {n_done + 1}")
            except Exception:
                log.debug("sample progress callback failed", exc_info=True)
        pair = list(range(max(0, k - max(1, int(below))), k + 1)) if k >= 1 else ([0, 1] if n > 1 else [0])
        w0, c0 = time.perf_counter(), time.process_time()
        secs = section_planes(arr, heights[pair], 0, float(profile.min_trace_mm))
        w1, c1 = time.perf_counter(), time.process_time()
        L = [SliceLayer(k=kk, z_mm=float(heights[kk]), polygons=_thin_polys(pp, rec, thin, profile), dropped_subtrace=dd)
             for kk, (pp, dd, rec) in zip(pair, secs)]
        if len(L) == 1:
            L = [SliceLayer(k=-1, z_mm=L[0].z_mm - dz), L[0]]
        cc, ck, cs, _ = _timed_pair(L, profile, window, thin)
        samples["cpu"].append(((c1 - c0) / len(pair), cc, ck, cs))
        w2 = time.perf_counter()
        samples["wall"].append(((w1 - w0) / len(pair), (w2 - w1) * cc / max(cc + ck + cs, 1e-12),
                                (w2 - w1) * ck / max(cc + ck + cs, 1e-12), (w2 - w1) * cs / max(cc + ck + cs, 1e-12)))
        if records is not None:
            records.append((int(k), samples["cpu"][-1], samples["wall"][-1]))
    cpu = np.asarray(samples["cpu"], dtype=float)
    # CPU seconds of this process = the time on an otherwise idle core: independent of what else the machine is
    # doing while we sample (wall-clock samples on a loaded machine measured the load, not the job).  Windows'
    # process clock ticks every ~16 ms, so tiny jobs (< EST_MIN_CPU_S sampled) use the wall clock instead.
    if cpu.sum() >= EST_MIN_CPU_S:
        return cpu.mean(axis=0), len(cpu)
    return np.asarray(samples["wall"], dtype=float).mean(axis=0), len(cpu)


def _stage_seconds(per: np.ndarray, n: int, w: int) -> dict[str, float]:
    """Predicted seconds of the per-layer stages for n layers on w workers (the estimate's parallel model)."""
    from .slicer.parallel import PARALLEL_MIN_SECONDS, PROBE_S
    out = {}
    for name, j in (("slice", 0), ("classify", 1), ("checks", 2), ("support", 3)):
        t = float(per[j]) * n
        if w > 1 and name != "checks" and t >= PROBE_S + PARALLEL_MIN_SECONDS:
            t = PROBE_S + (t - PROBE_S) / (w * PARALLEL_EFFICIENCY)
        out[name] = t
    return out


CALIBRATE_MIN_LAYERS = 1      # every job with a progress consumer may time sample layers for its ETA ...
CALIBRATE_BUDGET_S = 1.5
#: [ASSUMED] (ours; a limit set 2026-11-13: at most about 5 %): ... but timing sample layers for the
#: time-left estimate may cost about this share of the job at most.  A sample does the work of about window + 1
#: layers, so a job shorter than (window + 1) / share layers (120 at the 5-layer window) times none and uses the run's
#: own rates only; a longer one times up to 3, and no further sample once the sampling has taken the share of the
#: job's predicted wall seconds.
ETA_SAMPLE_SHARE = 0.05


#: [ASSUMED] (ours, 2026-11-13: a time-left figure is of no use on a job that ends in a few
#: seconds): a job predicted shorter than this — its layers at the per-layer seconds of one probe (one layer pair
#: at mid-height, the cheapest sample) — times no window samples and uses the run's own rates only.
ETA_MIN_JOB_S = 5.0


def eta_sample_count(n_layers: int, window: int, predicted_s: Optional[float] = None) -> int:
    """How many sample layers a job of `n_layers` may time for its time-left estimate (`ETA_SAMPLE_SHARE`), given
    its predicted seconds (`ETA_MIN_JOB_S`; None = not known yet)."""
    if predicted_s is not None and predicted_s < ETA_MIN_JOB_S:
        return 0
    return 3 if ETA_SAMPLE_SHARE * n_layers >= window + 1 - 1e-9 else 0


def _calibrate_eta(rp: _Reporter, mesh, profile: ProcessProfile, heights: np.ndarray, w: int, thin: str,
                   T: dict) -> None:
    """Before the slice stage: time sample layers for the time-left estimate of a job long enough for them
    (`eta_sample_count`: the layer count, then one probe pair) and hand the prediction to `rp.calibrate`."""
    from .slicer.support import ANGLE_WINDOW_LAYERS
    n = len(heights)
    if eta_sample_count(n, ANGLE_WINDOW_LAYERS) <= 0:
        return
    t0 = time.perf_counter()
    try:
        probe: list = []                         # one layer pair at mid-height: is the job long enough?
        _sample_costs(mesh, profile, heights, 1, CALIBRATE_BUDGET_S, 1, thin, records=probe, cancel=rp.cancel)
        pred = n * float(sum(probe[0][2])) if probe else 0.0
        n_eta = eta_sample_count(n, ANGLE_WINDOW_LAYERS, pred)
        if n_eta <= 0:
            T["eta_probe"] = time.perf_counter() - t0
            return
        recs: list = []
        # each sample with the layers its SUPPORT check looks down to (the window), as the run checks it
        per, _ = _sample_costs(mesh, profile, heights, n_eta, CALIBRATE_BUDGET_S, 1, thin, below=ANGLE_WINDOW_LAYERS,
                               records=recs, cancel=rp.cancel, max_share=ETA_SAMPLE_SHARE)
        est_s = _stage_seconds(per, n, w)
        est_s.update(overhang=1e-3, report=0.05 * sum(est_s.values()) / 20.0)
        pos = [(k + 0.5) / n for k, _, _ in recs]
        shape = {st: (pos, [r[1][j] for r in recs]) for j, st in enumerate(("slice", "classify", "checks", "support"))}
        rp.calibrate(est_s, shape)
        T["eta_calibration"] = time.perf_counter() - t0
    except Cancelled:
        raise
    except Exception as exc:                     # the progress bar only; never fatal
        log.debug("ETA calibration skipped: %s", exc)


def estimate_slice(mesh, profile: ProcessProfile, *, target_height_mm: Optional[float] = None,
                   scale: Optional[float] = None, sample_layers: int = 20,
                   workers: Optional[int] = None, z_scale: Optional[float] = None,
                   thin: str = "widen", progress=None) -> SliceEstimate:
    """How many layers and how long, BEFORE slicing (v0.3, P2).  v1.3: `progress(fraction, stage)`
    when given (any thread; never raises into the estimate): preparing the mesh, the overhang check, the samples.  `mesh` as loaded; pure function of
    (mesh, profile, target height / scale, sample_layers, workers) — safe to cache.

    Method (ours): the scaled mesh is prepared exactly as the pipeline does; up to `sample_layers` layers at the
    midpoints of equal strata are timed in van der Corput order (so any prefix covers the height) until
    EST_BUDGET_S is spent (≥ EST_MIN_SAMPLES when they fit): each sample slices layers k−1 and k (the real
    slicer), classifies them (with the v1.1 thin-wall traces, as the pipeline), runs the rule checks (and the
    thin-wall CLEARANCE check) and the SUPPORT check of layer k on that WHOLE 2-layer plan,
    in process CPU seconds (= an idle core; wall clock when too little CPU time was sampled to resolve).  Only
    huge layers (> EST_FULL_POLYS contours or > (EST_FULL_SIDE_DROPLETS droplets)² of area) are sub-sampled
    (≤ 24 small contours scaled by count; ≤ 4 large ones clipped to 40-droplet windows scaled by area — biased
    high).  Per-layer mean × layers + fixed costs (prepare and overhang measured; repair and mesh report from
    per-face rates measured in P1).  With workers > 1 the slice / classify / SUPPORT stages are divided by
    workers × PARALLEL_EFFICIENCY plus POOL_START_S when they are long enough to go parallel
    ([ASSUMED] model).  Raises ValueError for the inputs `slice_mesh_obj` refuses."""
    from .io.stl import prepare_mesh
    from .model import SliceLayer
    from .slicer.overhang import mesh_overhang
    from .slicer.parallel import PARALLEL_MIN_SECONDS, PROBE_S, resolve_workers
    from .slicer.slice import layer_heights, section_polygons
    _check_inputs(mesh, target_height_mm, scale, z_scale, thin)
    if int(sample_layers) < 1:
        raise ValueError("sample_layers must be ≥ 1")
    w = resolve_workers(workers)
    factor = _scale_factor(mesh, target_height_mm, scale)                 # X / Y (and Z unless z_scale)
    fz = _scale_factor(mesh, target_height_mm, scale, z_scale)
    H = float(mesh.extents[2]) * fz
    dz = profile.layer_height_mm
    heights = layer_heights(0.0, H, dz, z_tol_layers(mesh, fz, dz)) if H > 0 else np.zeros(0)
    n = len(heights)
    est = SliceEstimate(n_layers=n, height_mm=H, scale=factor, est_seconds=None, workers=w)
    if z_scale is not None and fz != factor:
        est.notes.append(f"height scaled separately: X / Y ×{factor:.6g}, Z ×{fz:.6g} (size-to-fit, v0.6)")
    if n == 0:
        est.est_seconds = 0.0
        est.notes.append("no layers: the mesh has no height at this scale")
        return est
    n_faces = len(mesh.faces)

    def _p(f: float, text: str) -> None:
        if progress is not None:
            try:
                progress(f, text)
            except Exception:
                log.debug("estimate progress callback failed", exc_info=True)
    _p(0.02, "Preparing the mesh")
    t0 = time.perf_counter()
    m, _ = prepare_mesh(mesh, target_height_mm=target_height_mm, scale=scale, z_scale=z_scale)
    _p(0.30, "Checking overhangs")
    t_prep = time.perf_counter() - t0
    t0 = time.perf_counter()
    try:
        mesh_overhang(m, profile.critical_angle_deg, profile=profile)
    except Exception:
        log.debug("estimate overhang check failed", exc_info=True)
    t_oh = time.perf_counter() - t0
    try:
        watertight = bool(mesh.is_watertight and mesh.is_winding_consistent)
    except Exception:
        watertight = False
    t_rep = 0.0 if watertight else REPAIR_S_PER_FACE * n_faces
    t_start = time.perf_counter()
    _p(0.40, "Timing sample layers")
    per, n_samples = _sample_costs(m, profile, heights, sample_layers, EST_BUDGET_S, EST_MIN_SAMPLES, thin,
                                   progress=(lambda f, t: _p(0.40 + 0.58 * f, t)) if progress is not None else None)
    stage = per * n
    t_report = REPORT_S_PER_FACE * n_faces + 2e-5 * n      # [ASSUMED] summary / notes per layer (ours, P1)
    serial = t_rep + t_prep + float(stage.sum()) + t_oh + t_report
    total = serial
    par_note = "serial (workers = 1)"
    if w > 1:
        total = t_rep + t_prep + float(stage[2]) + t_oh + t_report
        went = False
        for j in (0, 1, 3):
            t = float(stage[j])
            if t >= PROBE_S + PARALLEL_MIN_SECONDS:
                total += PROBE_S + (t - PROBE_S) / (w * PARALLEL_EFFICIENCY)
                went = True
            else:
                total += t
        if went:
            total += POOL_START_S
            par_note = (f"{w} worker processes on the long per-layer stages (model: ÷ {w} × {PARALLEL_EFFICIENCY:g} "
                        f"efficiency + {POOL_START_S:g} s start-up [ASSUMED])")
        else:
            par_note = f"{w} workers allowed, but no stage is long enough to go parallel (serial estimate)"
    est.est_seconds = float(total)
    est.sample_layers = n_samples
    est.seconds_per_layer = float(per.sum())
    est.needs_confirmation = bool(n > LAYER_CONFIRM or total > SECONDS_CONFIRM)
    est.notes += [
        f"{n:,} layers of {profile.layer_height_um:g} µm [ASSUMED layer height] for a {H * 1000:.1f} µm build "
        f"(scale x{factor:.6g} of the mesh as loaded)",
        f"timed {n_samples} of {n:,} layers (stratum midpoints, CPU s; ≤ {EST_BUDGET_S:g} s budget; took "
        f"{time.perf_counter() - t_start:.1f} s): per layer slice {per[0]:.3g} s, classify {per[1]:.3g} s, "
        f"checks {per[2]:.3g} s, support {per[3]:.3g} s (ours)",
        f"fixed: prepare {t_prep:.2f} s, overhang {t_oh:.2f} s (measured), repair {t_rep:.2f} s, "
        f"report {t_report:.2f} s (per-face rates from P1, [ASSUMED] on this machine)",
        par_note,
        "an estimate: per-layer cost varies with the geometry; sub-sampled big layers and the cross-layer "
        "passes (tracking, clearance runs) are extrapolated — expect within about ×2 (P2 checks), not exact"]
    if est.needs_confirmation:
        why = []
        if n > LAYER_CONFIRM:
            why.append(f"{n:,} layers > {LAYER_CONFIRM:,}")
        if total > SECONDS_CONFIRM:
            why.append(f"~{_fmt_s(total)} > {_fmt_s(SECONDS_CONFIRM)}")
        est.notes.append("needs confirmation: " + " and ".join(why))
    plog.info("estimate: %d layers, %.1f µm, scale x%.6g, ~%s%s", n, H * 1000, factor, _fmt_s(total),
              " — needs confirmation" if est.needs_confirmation else "")
    return est


#: The suggestion gives at least this many layers at the profile's layer height, and keeps ×1
#: only when the deposition time as loaded is at most MAX_SUGGEST_PRINT_H hours (S5 metric, estimated from sampled
#: layers).  v1.3 (the printing sets no minimum layer count): ONE layer — the
#: minimum printable scale stands however few layers it gives.  Was 50 (ours [ASSUMED], 2026-10-24).
MIN_SUGGEST_LAYERS = 1
MAX_SUGGEST_PRINT_H = 12.0


def suggest_scale(mesh, profile: ProcessProfile, *, survive_fraction: float = 0.95) -> ScaleSuggestion:
    """The auto-scale suggestion, with the height and layer count at the profile's layer height.

    Rule ("never shrink a model that already prints"):

    1. ×1 when the model AS LOADED keeps ≥ ``survive_fraction`` of its contour area above the min trace, has
       ≤ ``progress.LAYER_CONFIRM`` layers, and its estimated deposition time (``estimate_print_time``, sampled layers,
       shutter cycles ignored) is ≤ ``MAX_SUGGEST_PRINT_H = 12 h``; otherwise ``slicer.scale.min_printable_scale``
       (large files are scaled down, unprintable small ones up; above 12 h a note gives both print times).
    2. Never fewer than ``MIN_SUGGEST_LAYERS`` layers: ``scale = max(that, MIN_SUGGEST_LAYERS * layer_height / mesh_height)``
       — a note says when this floor wins. When the suggestion still takes > 12 h, a note gives both.

    The minimum printable scale itself is the area test of ``slicer.scale``: the smallest scale at which ≥ 95 % of
    the probed contour area is at least the min trace thick. ``report`` holds the minimum printable scale for
    reference. An open mesh is repaired first as the CLI ``min-scale`` command and pipeline do (``repair_if_needed``,
    best-effort). Pure function of ``(mesh, profile, survive_fraction)`` — safe to cache. ``scale`` is the exact
    float the pipeline will use."""
    from .io.stl import repair_if_needed
    from .slicer.scale import min_printable_scale
    from .slicer.slice import layer_heights
    notes: list[str] = []
    m = mesh
    try:
        m, rep_notes = repair_if_needed(mesh)
        notes += [f"mesh repair: {r}" for r in rep_notes]
    except Exception as exc:                      # best-effort, as in the pipeline
        notes.append(f"mesh repair failed ({exc}); probing the mesh as loaded")
    rep = min_printable_scale(m, profile, survive_fraction=survive_fraction)
    dz = profile.layer_height_mm

    def n_at(scale: float, height_mm: float) -> int:
        return len(layer_heights(0.0, float(height_mm), dz, z_tol_layers(m, scale, dz))) if height_mm > 0 else 0

    def pt(scale: float) -> Optional[PrintTimeEstimate]:
        try:
            return estimate_print_time(m, profile, scale=scale)
        except Exception as exc:                  # advice only — never fatal
            notes.append(f"print-time estimate failed at x{scale:.6g} ({exc.__class__.__name__}: {exc})")
            return None

    rule = (f"min-printable-scale: smallest uniform scale at which >= {survive_fraction:.0%} of contour area "
            f"survives the {profile.min_trace_um:g} um min trace ({rep.n_probe_layers} probe levels)")
    H0 = float(rep.source_height_mm or 0.0)
    f1 = rep.fraction_at_scale_1
    n1 = n_at(1.0, H0) if H0 > 0 else 0
    keep1 = f1 is not None and f1 >= survive_fraction and 0 < n1 <= LAYER_CONFIRM
    pt1 = pt(1.0) if keep1 else None
    too_long = keep1 and pt1 is not None and pt1.hours is not None and pt1.hours > MAX_SUGGEST_PRINT_H
    if keep1 and not too_long:
        scale = 1.0
        method = (f"as loaded (x1): the model already prints — {f1:.1%} >= {survive_fraction:.0%} of its contour "
                  f"area survives the {profile.min_trace_um:g} um min trace at x1, {n1:,} layers <= "
                  f"{LAYER_CONFIRM:,}" + (f" and ~{_fmt_h(pt1.seconds)} <= {MAX_SUGGEST_PRINT_H:g} h of deposition"
                                          if pt1 is not None and pt1.seconds is not None else "")
                  + f", so it is not shrunk (rule: {rule})")
        notes.append(f"kept as loaded (x1, {H0 * 1000:.1f} µm tall, {n1:,} layers): the model already prints; "
                     + (f"the minimum printable scale would be x{rep.scale:.6g} — type it to shrink the model"
                        if rep.scale is not None else "no smaller scale was computed"))
    else:
        scale = rep.scale
        method = rule
        if rep.scale is None:
            notes.append(f"no scale reaches {survive_fraction:.0%} — type a height or scale yourself")
    floor_note = None
    from .sizing import min_layers_words
    least = min_layers_words(MIN_SUGGEST_LAYERS)
    if scale is not None and H0 > 0:
        s_floor = MIN_SUGGEST_LAYERS * dz / H0
        for _ in range(64):                       # the float that really gives the minimum (usually the first)
            if n_at(s_floor, H0 * s_floor) >= MIN_SUGGEST_LAYERS:
                break
            s_floor = float(np.nextafter(s_floor, math.inf)) * (1.0 + 1e-12)
        if scale < s_floor:
            floor_note = (f"raised to {least}: x{scale:.6g} gives {n_at(scale, H0 * scale):,} layers "
                          f"({H0 * scale * 1000:.2f} µm) — x{s_floor:.6g} gives {least} "
                          f"({MIN_SUGGEST_LAYERS * profile.layer_height_um:g} µm)")
            scale = s_floor
            method = (f"{method}; then at least {least} at {profile.layer_height_um:g} um "
                      f"(scale >= {MIN_SUGGEST_LAYERS} x layer height / mesh height)")
    height = None if scale is None else H0 * scale
    n_layers = None if scale is None else n_at(scale, height)
    pts = pt(scale) if scale is not None else None
    if scale is not None and scale != 1.0:
        why = ("" if f1 is None else
               f"; as loaded {f1:.1%} survives" + (f" but {n1:,} layers > {LAYER_CONFIRM:,}"
                                                   if f1 >= survive_fraction and n1 > LAYER_CONFIRM else ""))
        notes.append(f"suggested scale x{scale:.6g} → {height * 1000:.1f} µm tall, {n_layers:,} layers "
                     f"of {profile.layer_height_um:g} µm [ASSUMED layer height]{why}")
    if too_long:
        notes.append(f"print time ~{_fmt_h(pt1.seconds)} as loaded → "
                     + (f"~{_fmt_h(pts.seconds)} at x{scale:.6g}" if pts is not None and pts.seconds is not None
                        else f"x{scale:.6g}")
                     + f": above {MAX_SUGGEST_PRINT_H:g} h as loaded, so the minimum printable scale is suggested "
                       "(deposition time = path length / scan speed, shutter cycles ignored [ASSUMED])")
    if floor_note:
        notes.append(floor_note)
    if pts is not None and pts.hours is not None and scale is not None and pts.hours > MAX_SUGGEST_PRINT_H:
        # decided 2026-10-24: the layer floor wins over the 12 h rule; the
        # print time is shown
        notes.append((f"{least} floor → x{scale:.6g}; " if floor_note else f"x{scale:.6g}: ")
                     + f"est. ~{_fmt_h(pts.seconds)} > {MAX_SUGGEST_PRINT_H:g} h of deposition at the suggestion — "
                     + ("the floor wins over the 12 h rule (decided 2026-10-24); the print time is shown"
                        if floor_note else "the 12 h rule only decides whether x1 is kept")
                     + " [ASSUMED estimate]")
    if pts is not None and pts.seconds is not None and scale is not None:
        notes.append(f"print time at the suggestion: ~{_fmt_h(pts.seconds)} ({pts.length_mm:,.0f} mm of path at "
                     f"{profile.scan_speed_mm_s:g} mm/s, estimated from {pts.sample_layers} sampled layers; shutter "
                     "cycles ignored) [ASSUMED] (ours)")
    sug = ScaleSuggestion(scale=scale, height_mm=height, n_layers=n_layers, method=method,
                          survive_fraction=float(survive_fraction), report=rep, notes=notes + list(rep.notes))
    plog.info("scale suggestion: %s", notes[-1] if notes else method)
    return sug


def _empty_result(mesh, profile: ProcessProfile, name: str, passes: int, cal_box_mm, source_stl,
                  scale_note: str, repairs: list[str], notes: list[str], timings: dict,
                  overhang=None) -> SliceResult:
    plan = BuildPlan(name=safe_command_name(name), profile=profile, passes=passes, cal_box_mm=cal_box_mm,
                     source_stl=source_stl, scale_note=scale_note)
    run_all_checks(plan)
    res = SliceResult(plan=plan, mesh=mesh, repairs=list(repairs), overhang=overhang, scale_note=scale_note,
                      notes=list(notes), timings=timings)
    flag = _overhang_flag(res)
    if flag is not None:
        plan.flags.append(flag)
    res.notes += [n for n in _notes(res) if n not in res.notes]
    return res


#: v0.4.2 [ASSUMED] — for the maintainer to confirm: a layer is WARN when at least this share of its design area is
#: narrower than the min trace (dropped, not printed); FAIL when everything on it is dropped
DROPPED_LAYER_WARN_SHARE = 0.05


def _dropped_flags(layers: list, profile: ProcessProfile) -> list[Flag]:
    """Per-layer DROPPED flags (v0.4.2): what the min-trace filter removed from a layer is not printed — FAIL when
    nothing on the layer is left, WARN when ≥ DROPPED_LAYER_WARN_SHARE of its design area is gone."""
    out: list[Flag] = []
    mt = float(profile.min_trace_um)
    for L in layers:
        a_drop = float(getattr(L, "dropped_area_mm2", 0.0) or 0.0)
        if a_drop <= 0.0:
            continue
        a_kept = float(sum(p.area for p in (L.polygons or [])))
        share = a_drop / (a_drop + a_kept) if (a_drop + a_kept) > 0 else 1.0
        gone = list(getattr(L, "dropped_polygons", None) or [])
        big = max(gone, key=lambda p: p.area) if gone else None
        rp_ = big.representative_point() if big is not None else None     # inside the contour (a ring's centroid is not)
        xy = (float(rp_.x), float(rp_.y)) if rp_ is not None else None
        n = int(L.dropped_subtrace)
        if a_kept <= 0.0:
            out.append(Flag(Severity.FAIL, "DROPPED",
                            f"k={L.k}: everything on this layer ({n} contour(s), {a_drop * 1e6:,.0f} µm²) is narrower "
                            f"than the {mt:g} µm min trace — nothing is printed here; scale the model up (the "
                            "suggested size / `min-scale`)", k=L.k, xy_mm=xy))
        elif share >= DROPPED_LAYER_WARN_SHARE:
            out.append(Flag(Severity.WARN, "DROPPED",
                            f"k={L.k}: {n} contour(s) ({a_drop * 1e6:,.0f} µm², {share:.0%} of this layer's design) "
                            f"are narrower than the {mt:g} µm min trace and are NOT printed (≥ "
                            f"{DROPPED_LAYER_WARN_SHARE:.0%} [ASSUMED])", k=L.k, xy_mm=xy))
    return out


def _fillet_flags(fillets: list, profile: ProcessProfile) -> list[Flag]:
    """One INFO flag per layer changed by a squared-off edge fillet (v0.4.2)."""
    out: list[Flag] = []
    for f in fillets:
        h_um, w_um = (f.z1_mm - f.z0_mm) * 1000.0, f.width_mm * 1000.0
        where = "bottom edge" if f.kind == "bottom" else "top edge"
        for k in f.layers:
            out.append(Flag(Severity.INFO, "FILLET",
                            f"k={k}: the {where} fillet / chamfer of the STL (≈{h_um:.1f} µm tall, ≈{w_um:.0f} µm wide) "
                            "is squared off to a sharp edge here — this layer prints the wall's full section "
                            "(`--keep-fillets` prints it as designed)", k=k))
    return out


@dataclass
class _Staged:
    """What `_classify_stage` hands to `_finish_result` (v1.0: the stages after the slice, shared by `slice_mesh_obj` and
    `slice_sections`)."""
    layers: list
    stats: dict
    widen: dict
    fillets: list
    cls: Any
    plan: BuildPlan
    support: Any


def _classify_stage(layers: list, stats: dict, profile: ProcessProfile, rp: _Reporter, T: dict, notes: list, mesh,
                    pool, *, name: str, passes: int, cal_box_mm, source_stl, scale_note: str, square_fillets: bool,
                    thin: str, growth: str, edge: str, fill: str, extra_columns: Optional[list] = None,
                    design: Optional[dict] = None, keep_open=None, traced: Optional[list] = None,
                    no_strut=None) -> _Staged:
    """`slice_mesh_obj` from the sliced layers on, up to SUPPORT (v1.0 extraction, code unchanged): widen, edge fillets
    (only with a mesh), the slice stage's result line, classify, the BuildPlan, the rule checks and SUPPORT.
    `extra_columns` (explicit pillars) join the plan's columns and `design` becomes `plan.design` BEFORE the checks
    (`slice_sections`; both None for `slice_mesh_obj`)."""
    from .slicer.classify import classify
    from .slicer.support import check_support
    widen: dict = {"mode": thin}
    if thin == "widen":                     # v0.6: the min-trace filter's contours print as one trace
        from .slicer.widen import apply_widen
        widen.update(apply_widen(layers, profile))
        stats["dropped_area_mm2"] = max(0.0, float(stats.get("dropped_area_mm2", 0.0)) - widen["area_mm2"])
        stats["kept_area_mm2"] = float(stats.get("kept_area_mm2", 0.0)) + widen["area_mm2"]
    # v0.4.2: 3D edge fillets → the sharp edge they round (2D, vertical-edge fillets untouched)
    fillets: list = []
    if square_fillets and mesh is not None:      # v1.0: slice_sections without a source mesh has no 3D fillets
        try:
            from .slicer.fillets import find_edge_fillets, square_off
            fillets = find_edge_fillets(mesh, profile.droplet_mm)
            square_off(layers, fillets)
            fillets = [f_ for f_ in fillets if f_.layers]
        except Exception as exc:             # never fatal: slice the mesh as it is
            notes.append(f"edge-fillet check failed ({exc.__class__.__name__}: {exc}); fillets kept as designed")
            fillets = []
    n_poly = sum(len(L.polygons) for L in layers)
    rp.end(f"sliced {len(layers):,} layers in {_fmt_s(T['slice'])}: {n_poly:,} contour(s) kept, "
           + (f"{widen['features']:,} of them narrower than the {profile.min_trace_um:g} µm min trace (widened to "
              f"one trace), {sum(L.dropped_subtrace for L in layers):,} noise dropped" if thin == "widen" else
              f"{sum(L.dropped_subtrace for L in layers):,} narrower than the {profile.min_trace_um:g} µm min trace"))
    t0 = time.perf_counter()
    rp.begin("classify", f"classifying {n_poly:,} contour(s) (struts / walls / fill)")
    from .slicer.classify import PREP_SPAN
    rp.work.contours_classified = n_poly
    cls = classify(layers, profile, fill_style=fill, edge=edge, pool=pool,
                   on_layer=rp.counted_hook("classifying", "layers_classified", PREP_SPAN[2]),
                   on_prep=rp.prep_hook(), keep_open=keep_open, traced=traced, no_strut=no_strut)   # v1.5 E1 / P3, v1.6
    # v1.1: thin walls of a wider section — the parts of a printed section that no
    # bead or drop reaches (Benchy's hull side walls) — print as one trace along their middle with widening on, and
    # are flagged as skipped with it off (`slicer.widen.find_thin_walls`; the classify rules are unchanged)
    from .slicer.widen import insert_by_layer
    tw_paths, tw = _thin_walls(layers, list(cls.paths), list(cls.columns) + list(extra_columns or []), profile,
                               widen=(thin == "widen"))
    if tw_paths:
        cls.paths = insert_by_layer(list(cls.paths), tw_paths)
    widen.update(tw)
    T["classify"] = time.perf_counter() - t0
    rp.end(f"{len(cls.columns):,} column(s), {len(cls.paths):,} path(s) in {_fmt_s(T['classify'])}"
           + (f" ({len(tw_paths):,} of them along thin walls of wider sections)" if tw_paths else ""))
    plan = BuildPlan(name=safe_command_name(name), profile=profile, layers=layers,
                     columns=list(cls.columns), paths=list(cls.paths), passes=passes, cal_box_mm=cal_box_mm,
                     source_stl=source_stl, scale_note=scale_note)
    if extra_columns:                            # v1.0 (slice_sections): explicit pillars, checked like the rest
        plan.columns += list(extra_columns)
    if design is not None:                       # v1.0: what each layer is meant to cover (preview.coverage)
        plan.design = dict(design)
    ec = cls.counts
    if ec.get("edge_inset") or ec.get("edge_fallback"):   # v0.8: say where the fill outlines sit
        plan.extra_header.append(
            f"fill edges ({edge}): {ec.get('edge_inset', 0):,} section(s) inset by half the "
            f"{profile.line_width_um:g} um line width (bead edge on the design contour: holes and gaps keep "
            f"their size), {ec.get('edge_contour', 0):,} on the contour"
            + (f", {ec['edge_fallback']:,} kept on the contour (an inset would split them)"
               if ec.get("edge_fallback") else "")
            # v1.5 E1: decided per body; a wall thinner than one line keeps its outline on the design there only
            + (f"; {ec['edge_partial']:,} of the inset ones keep the outline on the design only within one line of a "
               f"wall thinner than one line" if ec.get("edge_partial") else "")
            + (f"; {ec['edge_keep_open']:,} with the bead inside the material next to a kept-open space"
               if ec.get("edge_keep_open") else "")
            + (f"; {ec['edge_keep_short']:,} where a kept-open edge could not take the bead inside"
               if ec.get("edge_keep_short") else ""))
    plan.growth_mode = growth                    # v0.7: STEP checks the drops growth matching will print
    t0 = time.perf_counter()
    rp.begin("checks", "checking angles, overlap, clearance, convergence, sub-trace")
    run_all_checks(plan, cancel=SCOPE_STOP)      # sets plan.flags; authoritative for Column.lean_deg (the stop
    #                                              point inside: the user's stop only, `progress.poll`)
    rp.work.layers_rule_checked = len(plan.layers)
    T["rules"] = time.perf_counter() - t0
    rp.end(f"rule checks done in {_fmt_s(T['rules'])}: {_flag_line(plan.flags)}")
    t0 = time.perf_counter()
    support = None
    rp.begin("support", "checking that every deposit sits on the layer below (SUPPORT)")
    try:
        support = check_support(plan, on_layer=rp.counted_hook("support check", "layers_support_checked"), pool=pool)
        rp.work.deposits_support_checked = int(support.n_checked)
        rp.work.support_refine_calls = int(support.n_refine)
    except Exception as exc:                     # report, never fatal.  `Cancelled` is an Exception: a chain
        #                                          budget's stop from the per-layer hook is noted here as before
        if isinstance(exc, Cancelled) and (stop_requested(rp.cancel) or SCOPE_STOP.cancelled):
            raise                                # the user's stop ends the slice here (not a "failed" note)
        notes.append(f"SUPPORT check failed: {exc}")
        if not isinstance(exc, Cancelled):       # v1.8 (E5): a defect is a FAIL, never a silent pass (a budget's
            plan.flags.extend(check_error_flags("support check", exc))   # stop is raised by its chain, as before)
    T["support"] = time.perf_counter() - t0
    rp.end("SUPPORT: " + ("failed" if support is None else
                          f"{support.n_fail} FAIL, {support.n_warn} WARN of {support.n_checked} deposits")
           + f" in {_fmt_s(T['support'])}")
    return _Staged(layers=layers, stats=stats, widen=widen, fillets=fillets, cls=cls, plan=plan, support=support)


def _deposit_support_stage(plan: BuildPlan, rp: _Reporter, T: dict, notes: list, fast: bool = False) -> None:
    """The deposit check (`slicer.deposit_support`, asked for with ``deposit_support=True``): its WARN flags join
    `plan.flags` and one note says what it found (seconds in ``timings["deposit_support"]``).  Report, never fatal;
    it changes no geometry.  ``fast`` (off by default): the check's own finer, faster beads (1.9)."""
    from .slicer.deposit_support import check_deposit_support, deposit_support_flags
    t0 = time.perf_counter()
    rp.check()                                   # (no stage of its own: the progress stages are a fixed list)
    rep = None
    try:
        rep = check_deposit_support(plan, fast=fast)
        plan.flags.extend(deposit_support_flags(rep))
        notes.append(f"deposit check (as printed): {rep.n_nothing} piece(s) start over nothing, {rep.n_mostly} "
                     f"mostly over nothing (more than {rep.threshold * 100:g} % [ASSUMED]) on "
                     f"{len(rep.layers())} layer(s) — warnings only"
                     + ("; fast: beads drawn finer than the deposit model's, areas can differ slightly" if fast
                        else ""))
    except Exception as exc:                     # report, never fatal.  (`Cancelled` IS an Exception and would be
        #                                          caught here; this check polls no cancel, and the user's stop
        #                                          inside a stop scope is `StopNow`, a BaseException, which passes)
        notes.append(f"deposit check failed ({exc.__class__.__name__}: {exc})")
        if not isinstance(exc, Cancelled):       # v1.8 (E5): its warnings are not lost silently
            plan.flags.extend(check_error_flags("deposit check", exc))
    T["deposit_support"] = time.perf_counter() - t0


def _finish_result(st: _Staged, profile: ProcessProfile, rp: _Reporter, T: dict, notes: list, repairs: list, mesh,
                   result_mesh, *, scale_note: str, thin: str, growth: str, order: str, w: int, pool, ztol: float,
                   z_scale: Optional[float], t_all: float, deposit_support: bool = False,
                   deposit_support_fast: bool = False) -> SliceResult:
    """`slice_mesh_obj` after SUPPORT (v1.0 extraction, code unchanged): the gap check, the flag list, growth matching,
    the mesh overhang check (only with a `mesh`), the lean / mesh reports and the SliceResult (its `.mesh` =
    `result_mesh`).  ``deposit_support`` (off by default): after growth matching, the deposit check
    (`slicer.deposit_support`) adds one WARN flag per printed piece that starts (mostly) over nothing."""
    from .io.stl import mesh_report
    from .slicer.growth import apply_growth, growth_flag, growth_hint
    from .slicer.overhang import column_lean_report, mesh_overhang
    layers, stats, widen, fillets, cls, plan, support = (st.layers, st.stats, st.widen, st.fillets, st.cls, st.plan,
                                                         st.support)
    gap_flags: list = []
    errs: list = []                              # v1.8 (E5): the FAIL flags of checks below that raised
    if thin == "widen":                          # the check picks its layers (slicer.widen.check_gaps)
        from .slicer.widen import check_gaps, widened_flags
        t0 = time.perf_counter()
        try:
            gap_rep, gap_flags = check_gaps(plan)
            widen.update(gap_rep.as_dict())
        except Exception as exc:                 # report, never fatal
            notes.append(f"gap check of the widened features failed ({exc.__class__.__name__}: {exc})")
            if not isinstance(exc, Cancelled):   # v1.8 (E5)
                errs.extend(check_error_flags("gap check of the widened features", exc))
        gap_flags = (widened_flags(layers, profile) if widen.get("features") or widen.get("thin_walls") else []) \
            + gap_flags
        T["gaps"] = time.perf_counter() - t0
    from .slicer.widen import thin_wall_clearance_flags, thin_wall_flags
    t0 = time.perf_counter()
    tw_clear: list = []
    try:                                         # v1.1: CLEARANCE of the thin-wall traces the path check cannot see
        tw_clear = thin_wall_clearance_flags(plan)
    except Exception as exc:                     # report, never fatal
        notes.append(f"clearance check of the thin-wall traces failed ({exc.__class__.__name__}: {exc})")
        if not isinstance(exc, Cancelled):       # v1.8 (E5)
            errs.extend(check_error_flags("clearance check of the thin-wall traces", exc))
    short: list = []
    if getattr(profile, "short_stroke_check", True):     # 1.9: a short one-trace stroke on many layers (a cone)
        from .slicer.short_stroke import check_short_strokes
        try:
            short = check_short_strokes(plan)
        except Exception as exc:                 # report, never fatal; its warnings are not lost silently
            notes.append(f"short-stroke check failed ({exc.__class__.__name__}: {exc})")
            if not isinstance(exc, Cancelled):
                errs.extend(check_error_flags("short-stroke check", exc))
    T["rules"] = T.get("rules", 0.0) + (time.perf_counter() - t0)
    plan.flags = (list(cls.flags) + list(plan.flags) + (list(support.flags) if support else [])
                  + _dropped_flags(layers, profile) + _fillet_flags(fillets, profile) + gap_flags
                  + thin_wall_flags(layers, profile) + tw_clear + short + errs)
    if tw_clear:                                 # v1.5 (B1): two traces that touch or join by design are INFO, as in
        try:                                     # an optimizer design (`rules.constraints.settle_clearance`)
            from .rules.constraints import settle_clearance
            settle_clearance(plan)
        except Exception as exc:                 # report, never fatal
            notes.append(f"settling the thin-wall clearance flags failed ({exc.__class__.__name__}: {exc})")
    # v0.7: growth matching AFTER the checks (they see every layer once) and the print order
    plan.order = order
    try:
        grow = apply_growth(plan, growth)
    except Exception as exc:                     # report, never fatal
        grow = None
        notes.append(f"growth matching failed ({exc.__class__.__name__}: {exc}) — one pass per layer")
        # 1.9: the plan then prints one pass per layer, but STEP judged the drops growth matching would print (a
        # left-out drop joins two layer steps, so a column can pass on those and fail drop by drop) and the feature
        # types no longer keep up with the layer height: the result is not what was checked — a FAIL, never a pass
        if not isinstance(exc, Cancelled):
            plan.flags.extend(check_error_flags("growth matching", exc))
    if grow is not None and grow.get("applied"):
        plan.growth = grow
        gf = growth_flag(grow)
        if gf is not None:
            plan.flags.append(gf)
        hint = growth_hint(plan, grow)
        if hint:
            notes.append(hint)
    if widen.get("features") or widen.get("gaps_closed") or widen.get("gaps_narrowed"):
        plan.extra_header.append(
            f"thin features: {widen['features']:,} contour(s) on {widen['layers']:,} layer(s) narrower than the "
            f"{profile.min_trace_um:g} um min trace print as one {profile.line_width_mm * 1000:g} um trace along their "
            f"centreline (widened)"
            + (f"; {widen.get('gaps_closed', 0)} gap(s) closed, {widen.get('gaps_narrowed', 0)} below the "
               f"{_clr_um(plan)} clearance" if widen.get("gaps_closed") or widen.get("gaps_narrowed") else ""))
    if widen.get("thin_walls"):                  # v1.1: thin walls of wider sections
        plan.extra_header.append(
            f"thin walls: {widen['thin_walls']:,} wall(s) of wider sections on {widen['thin_wall_layers']:,} layer(s), "
            f"narrower than the {profile.line_width_mm * 1000:g} um line, "
            + (f"print as one trace along their middle ({widen['thin_wall_paths']:,} path(s); widened)"
               if thin == "widen" else "are SKIPPED (widening off)"))
    if deposit_support:                          # off by default: nothing below runs without it
        _deposit_support_stage(plan, rp, T, notes, fast=deposit_support_fast)
    t0 = time.perf_counter()
    overhang = None
    rp.begin("overhang", f"mesh overhang below {profile.critical_angle_deg:g}°")
    if mesh is not None:                         # v1.0: slice_sections without a source mesh → SUPPORT decides alone
        try:
            # v0.4.2: the faces of squared-off edge fillets are no longer printed — out of the mesh check
            ign = None
            if fillets:
                ign = np.zeros(len(mesh.faces), dtype=bool)
                for f_ in fillets:
                    ign[f_.faces] = True
            # v1.6.0 (an optimized design's STL reopens without a FAIL): an STL this app wrote
            # as an optimized design (its header) is a stack of layers — its flat down-facing faces are the steps
            # between them, each judged on its layer as printed (SUPPORT), as the optimizer judged the design; they
            # are not mesh overhangs.  Any sloped face still counts.
            try:
                from .optimize.stack import read_design_header
                design = read_design_header(mesh)
            except Exception:                    # pragma: no cover - never breaks a slice
                design = None
            if design is not None:
                treads = np.asarray(mesh.face_normals, dtype=float)[:, 2] < -1.0 + 1e-9
                if treads.any():
                    ign = treads if ign is None else (ign | treads)
                    notes.append(f"an optimized design ({design['name'] or 'this file'}, written by ajslice "
                                 f"{design['version']}): its {int(treads.sum()):,} flat steps between layers are "
                                 "judged on their layers as printed (SUPPORT), not as mesh overhangs")
            why = ("ignored: squared-off edge fillets (printed as a sharp edge) and an optimized design's steps "
                   "between layers (judged on their layers)" if design is not None and fillets else
                   "of an optimized design's steps between layers, judged on their layers (SUPPORT)"
                   if design is not None else "of squared-off edge fillets ignored (printed as a sharp edge)")
            overhang = mesh_overhang(mesh, profile.critical_angle_deg, profile=profile, ignore_faces=ign,
                                     ignore_reason=why)
            plan.extra_header.append("overhang: " + overhang.summary())
        except Exception as exc:                 # report, never fatal
            notes.append(f"overhang report failed: {exc}")
            if not isinstance(exc, Cancelled):   # v1.8 (E5): its FAIL (the model-level mesh verdict) is not lost
                plan.flags.extend(check_error_flags("mesh overhang check", exc))
    T["overhang"] = time.perf_counter() - t0
    rp.end("overhang: " + (overhang.summary() if overhang is not None else
                           "failed" if mesh is not None else "no mesh — judged on the sections (SUPPORT)"))
    t0 = time.perf_counter()
    rp.begin("report", "lean report, mesh report, notes")
    lean = column_lean_report(plan.columns, profile.critical_angle_deg, profile.layer_height_mm,
                              strut_width_mm=cls.strut_width_mm, profile=profile)
    rep = {}
    if result_mesh is not None:
        try:
            rep = dict(mesh_report(result_mesh))
        except Exception as exc:
            rep = {}
            notes.append(f"mesh_report failed: {exc}")
    res = SliceResult(plan=plan, mesh=result_mesh, mesh_report=rep, repairs=list(repairs), overhang=overhang,
                      lean_report=lean, scale_note=scale_note, notes=notes, support=support,
                      classify_counts=dict(cls.counts), strut_width_mm=dict(cls.strut_width_mm),
                      near_miss=list(cls.near_miss), slice_stats=stats, timings=T,
                      workers=w if (pool is not None and pool.used_by) else 1, z_tol_layers=ztol,
                      fillets=list(fillets), widen=widen, z_scale=z_scale, work=rp.work)
    from .workmeter import count_slice
    count_slice(rp.work, layers)                 # the optimizer's work meter (a no-op outside an optimizer run)
    flag = _overhang_flag(res)
    if flag is not None:
        plan.flags.append(flag)
    flag = _open_mesh_flag(res)
    if flag is not None:
        plan.flags.append(flag)
    res.notes += _notes(res)
    T["report"] = time.perf_counter() - t0
    T["pipeline_total"] = time.perf_counter() - t_all
    rp.done(f"done in {_fmt_s(T['pipeline_total'])}: {plan.n_layers:,} layers, {len(plan.columns):,} columns, "
            f"{len(plan.paths):,} paths, {plan.predicted_features():,} predicted features | "
            f"{_flag_line(plan.flags)}")
    return res


def slice_mesh_obj(mesh, profile: ProcessProfile, *, name: str = "Sliced_part",
                   target_height_mm: Optional[float] = None, scale: Optional[float] = None,
                   z0_mm: Optional[float] = None, center_xy: bool = True, fill: str = "auto",
                   passes: int = 1, cal_box_mm: Optional[float] = None,
                   source_stl: Optional[str] = None, progress: Optional[ProgressCallback] = None,
                   cancel: Optional[CancelToken] = None, workers: Optional[int] = None,
                   square_fillets: bool = True, z_scale: Optional[float] = None, thin: str = "widen",
                   growth: str = "auto", order: str = "nearest", edge: str = "auto",
                   _reporter: Optional[_Reporter] = None, deposit_support: bool = False,
                   deposit_support_fast: bool = False) -> SliceResult:
    """Run the whole pipeline on an in-memory trimesh (app uploads, tests, synthetic meshes).

    ``deposit_support`` (off by default; the command line's ``--deposit-support``): one WARN flag per printed piece
    that starts over nothing or mostly over nothing, judged on the deposit (`slicer.deposit_support`).
    ``deposit_support_fast`` (off by default; ``--deposit-support-fast``, only with ``deposit_support``): that check
    with its own finer, faster beads (`check_deposit_support(fast=True)`; 1.9).

    v0.7 (the NMC coupon, 2026-10-28): ``growth`` — "auto" (default) repeats / skips walls, fills and pillar drops so
    each feature type keeps up with the layer height when the profile carries measured per-type rates (the 300-NMC
    preset; `slicer.growth`), "match" always, "off" never; ``order`` — the print order within a layer: "nearest"
    (default, `lisp.order`), "chain" (least travel) or "rows" (v0.1–v0.6).

    v0.6: ``thin="widen"`` (default) prints every contour thinner than the min trace as ONE trace
    along its centreline instead of dropping it, keeping the pattern's layout, and checks the gaps it narrows
    (`slicer.widen`: WIDENED INFO / GAP WARN flags, ``summary()["widened"]``); ``thin="drop"`` is v0.1–v0.5.
    ``z_scale`` (with ``scale``) gives Z its own factor — 'scale height separately' of the size-to-fit box
    (`sizing.fit_box`).

    v0.4.2: ``square_fillets`` (default True) squares off 3D edge fillets / chamfers at the bottom
    and top edges before classification (`slicer.fillets`); per-layer DROPPED flags mark what the min-trace filter
    removed (FAIL when nothing on a layer is printed).

    v0.3: `progress` gets a `ProgressEvent` for every stage (`progress.STAGES` order) and per-layer events
    in slice / classify / support (≥ every 1 % of the layers; every layer below 100), with fraction,
    elapsed, ETA and, about once a second, `preview` = the polygons of the layer just sliced.
    `cancel.check()` runs at every event: a cancel raises `progress.Cancelled` (nothing is written — the
    pipeline writes nothing anyway; the CLI writes only after it returns).  `workers` see module doc.
    When HEARTBEAT_S pass without an event (one heavy layer, the rule checks) a "… still working (N s)" event
    repeats the current step FROM A HELPER THREAD — `progress` must be thread-safe (append to a list / queue)."""
    from .io.stl import mesh_report, prepare_mesh, repair_if_needed
    from .slicer.classify import classify
    from .slicer.overhang import column_lean_report, mesh_overhang
    from .slicer.parallel import LazyPool, resolve_workers
    from .slicer.slice import MeshArrays, layer_heights, slice_mesh
    from .slicer.support import check_support

    if _reporter is None:                        # own reporter: heartbeat for the whole run, stopped on any exit
        rp = _Reporter(progress, cancel)
        rp.start_heartbeat()
        try:
            with stop_scope(cancel):             # the user's stop reaches the steps handed no cancel (`poll`)
                return slice_mesh_obj(mesh, profile, name=name, target_height_mm=target_height_mm, scale=scale,
                                      z0_mm=z0_mm, center_xy=center_xy, fill=fill, passes=passes,
                                      cal_box_mm=cal_box_mm, source_stl=source_stl, progress=progress, cancel=cancel,
                                      workers=workers,
                                      square_fillets=square_fillets, z_scale=z_scale, thin=thin, growth=growth,
                                      order=order, edge=edge, _reporter=rp, deposit_support=deposit_support,
                                      deposit_support_fast=deposit_support_fast)
        finally:
            rp.stop_heartbeat()
    rp = _reporter
    T: dict[str, float] = {}
    t_all = t0 = time.perf_counter()
    notes: list[str] = []
    repairs: list[str] = []
    _check_inputs(mesh, target_height_mm, scale, z_scale, thin)   # A4: input errors raise before slicing
    from .lisp.order import ORDERS
    from .slicer.growth import GROWTH_MODES, apply_growth, growth_flag, growth_hint
    if growth not in GROWTH_MODES:
        raise ValueError(f"growth must be one of {GROWTH_MODES} (got {growth!r})")
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS} (got {order!r})")
    from .slicer.classify import EDGE_MODES
    if edge not in EDGE_MODES:
        raise ValueError(f"edge must be one of {EDGE_MODES} (got {edge!r})")
    w = resolve_workers(workers)
    rp.begin("repair", f"checking the mesh ({len(mesh.faces):,} faces)")
    try:
        mesh, repairs = repair_if_needed(mesh)
    except Exception as exc:                     # repair is best-effort, never fatal
        notes.append(f"mesh repair failed ({exc}); slicing the mesh as loaded")
    rp.end("; ".join(repairs) if repairs else "mesh is watertight — no repair needed")
    if not float(mesh.extents[2]) > 1e-12:
        oh = oh_err = None
        try:
            oh = mesh_overhang(mesh, profile.critical_angle_deg, profile=profile)
        except Exception as exc:
            log.debug("zero-height mesh overhang check failed", exc_info=True)
            oh_err = None if isinstance(exc, Cancelled) else exc
        res = _empty_result(mesh, profile, name, passes, cal_box_mm, source_stl, "", repairs,
                            notes + ["zero-height mesh (Z extent 0): a flat sheet has no layers — nothing to slice"],
                            T, overhang=oh)
        if oh_err is not None:                   # v1.8 (E5): its verdict is not lost silently
            res.plan.flags.extend(check_error_flags("mesh overhang check", oh_err))
        rp.done("done: zero-height mesh, nothing to slice")
        return res
    rp.begin("scale", "scaling / centring the mesh")
    ztol = z_tol_layers(mesh, _scale_factor(mesh, target_height_mm, scale, z_scale), profile.layer_height_mm)
    mesh, scale_note = prepare_mesh(mesh, target_height_mm=target_height_mm, scale=scale, center_xy=center_xy,
                                    z_scale=z_scale)
    T["repair_prepare"] = time.perf_counter() - t0
    rp.end(scale_note)
    lo_z, hi_z = (float(v) for v in mesh.bounds[:, 2])
    zs = lo_z if z0_mm is None else float(z0_mm)
    n_planes = len(layer_heights(zs, hi_z, profile.layer_height_mm, ztol)) if hi_z > zs else 0
    if n_planes >= CALIBRATE_MIN_LAYERS and (rp.cb is not None or plog.isEnabledFor(logging.INFO)):
        _calibrate_eta(rp, mesh, profile, layer_heights(zs, hi_z, profile.layer_height_mm, ztol), w, thin, T)
    pool = LazyPool(w, MeshArrays.of(mesh)) if w > 1 else None
    try:
        t0 = time.perf_counter()
        stats: dict = {}
        rp.begin("slice", f"slicing {n_planes:,} layers at {profile.layer_height_um:g} µm [ASSUMED layer height]"
                          + (f" (up to {w} worker processes)" if w > 1 else ""))
        try:
            layers = slice_mesh(mesh, profile, profile.layer_height_mm, z0=z0_mm, stats=stats,
                                on_layer=rp.hook("slicing"), pool=pool, tol_layers=ztol)
            rp.work.layers_cut = len(layers)
        except ValueError as exc:
            if pool is not None:
                pool.close(wait=True)
            res = _empty_result(mesh, profile, name, passes, cal_box_mm, source_stl, scale_note, repairs,
                                notes + [f"nothing to slice: {exc}"], T)
            rp.done(f"done: nothing to slice ({exc})")
            return res
        T["slice"] = time.perf_counter() - t0
        st = _classify_stage(layers, stats, profile, rp, T, notes, mesh, pool, name=name, passes=passes,
                             cal_box_mm=cal_box_mm, source_stl=source_stl, scale_note=scale_note,
                             square_fillets=square_fillets, thin=thin, growth=growth, edge=edge, fill=fill)
    except BaseException:
        if pool is not None:
            pool.cancel()
            pool.close(wait=False)
        raise
    if pool is not None:
        pool.close(wait=True)
        notes += [n for n in pool.notes if n not in notes]
        if pool.used_by:
            T["pool_start"] = float(pool.t_start or 0.0)
    return _finish_result(st, profile, rp, T, notes, repairs, mesh, mesh, scale_note=scale_note, thin=thin,
                          growth=growth, order=order, w=w, pool=pool, ztol=ztol, z_scale=z_scale, t_all=t_all,
                          deposit_support=deposit_support, deposit_support_fast=deposit_support_fast)


# --------------------------------------------------------------------------- #
# v1.0 (contract ajslice/optimize/contracts.py): slice a SectionStack directly
# --------------------------------------------------------------------------- #
#: the note every section slice without a source mesh carries
SECTIONS_NOTE = ("sliced from design sections (optimizer stack), not from a mesh: the mesh overhang check is skipped — "
                 "SUPPORT judges every overhang on the cross-sections")
_ID_SAFE = re.compile(r"[^A-Za-z0-9_]")


def _sections_to_layers(stack, profile: ProcessProfile, stats: dict, rp: _Reporter) -> list:
    """The stack's sections → SliceLayers exactly as `slicer.slice.section_planes` finishes a plane: holes narrower
    than the min trace filled (`close_subtrace_holes`), contours narrower than it dropped and kept for widening
    (`_filter_subtrace`), the kept ones in canonical order; per-layer stats accumulated in layer order."""
    from .model import SliceLayer
    from .optimize.stack import section_parts
    from .slicer.slice import _canonical, _filter_subtrace, accumulate_plane_stats, apply_subtrace_rings, \
        close_subtrace_holes, init_plane_stats
    init_plane_stats(stats)
    mt = float(profile.min_trace_mm)
    n = stack.n_layers
    hook = rp.hook("preparing")
    out = []
    for k in range(n):
        polys = section_parts(stack.sections[k])
        filled: list = []
        gone: list = []
        polys, n_holes, a_holes = close_subtrace_holes(polys, mt, filled)
        kept, dropped, a_drop = _filter_subtrace(polys, mt, gone)
        kept = _canonical(kept)
        accumulate_plane_stats(stats, {"kept": float(sum(p.area for p in kept)), "dropped_area": a_drop,
                                       "prefiltered": 0, "holes": n_holes, "hole_area": a_holes}, k)
        out.append(SliceLayer(k=k, z_mm=float(stack.z_mm[k]), polygons=kept, dropped_subtrace=dropped,
                              dropped_polygons=gone, dropped_area_mm2=float(a_drop), filled_holes=filled))
        hook(k + 1, n, k, kept)
    apply_subtrace_rings(out, mt, stats)                 # 1.8 F1: rings of one body (`slicer.slice`)
    return out


def _pillar_columns(stack, profile: ProcessProfile) -> list:
    """contracts.PillarSpec → model.Column (one Arc per layer with a centre; ids XP_<spec id>)."""
    from .model import Column
    from .rules.constraints import lean_angle_deg
    n = stack.n_layers
    z = list(stack.z_mm)
    cols = []
    for spec in stack.pillars or []:
        centers = [(int(spec.k0) + i, float(c[0]), float(c[1])) for i, c in enumerate(spec.centers)
                   if c is not None and 0 <= int(spec.k0) + i < n]
        if not centers:
            continue
        cid = "XP_" + _ID_SAFE.sub("_", str(spec.id))[:40]
        col = Column(id=cid, centers=centers, radius_mm=float(spec.radius_mm), base_xy=(centers[0][1], centers[0][2]),
                     layer_name=f"PILLAR_{cid}")
        col.lean_deg = [lean_angle_deg(x1 - x0, y1 - y0, profile.lean_dz_mm(z[k1] - z[k0], "pillar"))
                        for (k0, x0, y0), (k1, x1, y1) in zip(centers, centers[1:])]
        col.min_lean_deg = min(col.lean_deg) if col.lean_deg else 90.0
        cols.append(col)
    return cols


def slice_sections(stack, profile: ProcessProfile, *, name: Optional[str] = None, mesh=None,
                   with_mesh: bool = False, fill: str = "auto", passes: int = 1, cal_box_mm: Optional[float] = None,
                   source_stl: Optional[str] = None, progress: Optional[ProgressCallback] = None,
                   cancel: Optional[CancelToken] = None, workers: Optional[int] = 1, square_fillets: bool = True,
                   thin: str = "widen", growth: str = "auto", order: str = "nearest", edge: str = "auto",
                   _reporter: Optional[_Reporter] = None, pair: Optional[dict] = None,
                   deposit_support: bool = False, deposit_support_fast: bool = False) -> SliceResult:
    """Classify a `contracts.SectionStack` exactly as `slice_mesh_obj` classifies the sections it cuts from a mesh
    (v1.0 contract; the optimizer's candidates): the min-trace filter (sub-trace holes filled, sub-trace contours
    widened to one trace with ``thin="widen"``), classify, the rule checks, SUPPORT, the gap check, growth matching and
    the reports — the same code (`_classify_stage` / `_finish_result`).  The stack's `PillarSpec`s become explicit
    `model.Column`s before the checks; ``plan.design[k]`` = layer k's section ∪ its pillar drops.

    ``mesh`` = the PREPARED source mesh of an UNMODIFIED stack (`optimize.stack.prepare_source`): with it the 3D edge
    fillets are squared off, the mesh OVERHANG check and the mesh report run and the cut's open-contour counts come from
    ``stack.meta["slice_stats"]`` — the result then equals `slice_mesh_obj` of that mesh.  Without it (any redesigned
    stack) only the section checks run (the staircase of a stack is no mesh to judge face angles on); ``with_mesh``
    sets ``result.mesh`` = `optimize.stack.stack_to_mesh(stack)` (else None).  Other keywords as `slice_mesh_obj`
    (``workers`` defaults to 1 here).  ``pair`` (None = as always): `ajslice.slicepair.slice_paired`.
    ``deposit_support`` (off by default): the deposit check's WARN flags (`slicer.deposit_support`); not with ``pair``.
    ``deposit_support_fast`` (off by default, only with ``deposit_support``): as `slice_mesh_obj`."""
    if pair is not None and deposit_support:
        raise ValueError("deposit_support is not available with pair")
    if _reporter is None:                        # the optimizer's work meter (a no-op outside an optimizer run)
        from .workmeter import count_geoms
        count_geoms("slice_input_vertices", stack.sections)
    if pair is not None:                         # off by default: the with-mesh and no-mesh results from one pass
        from .slicepair import slice_paired
        return slice_paired(stack, profile, pair, name=name, mesh=mesh, with_mesh=with_mesh, fill=fill, passes=passes,
                            cal_box_mm=cal_box_mm, source_stl=source_stl, progress=progress, cancel=cancel,
                            workers=workers, square_fillets=square_fillets, thin=thin, growth=growth, order=order,
                            edge=edge, _reporter=_reporter)
    if _reporter is None:
        rp = _Reporter(progress, cancel)
        rp.start_heartbeat()
        try:
            with stop_scope(cancel):             # the user's stop reaches the steps handed no cancel (`poll`)
                return slice_sections(stack, profile, name=name, mesh=mesh, with_mesh=with_mesh, fill=fill,
                                      passes=passes, cal_box_mm=cal_box_mm, source_stl=source_stl, progress=progress,
                                      cancel=cancel,
                                      workers=workers, square_fillets=square_fillets, thin=thin, growth=growth,
                                      order=order, edge=edge, _reporter=rp, deposit_support=deposit_support,
                                      deposit_support_fast=deposit_support_fast)
        finally:
            rp.stop_heartbeat()
    rp = _reporter
    from .lisp.order import ORDERS
    from .slicer.classify import EDGE_MODES
    from .slicer.growth import GROWTH_MODES
    from .slicer.parallel import LazyPool, resolve_workers
    if thin not in THIN_MODES:
        raise ValueError(f"thin must be one of {THIN_MODES} (got {thin!r})")
    if growth not in GROWTH_MODES:
        raise ValueError(f"growth must be one of {GROWTH_MODES} (got {growth!r})")
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS} (got {order!r})")
    if edge not in EDGE_MODES:
        raise ValueError(f"edge must be one of {EDGE_MODES} (got {edge!r})")
    if len(stack.z_mm) != len(stack.sections):
        raise ValueError(f"stack has {len(stack.sections)} sections but {len(stack.z_mm)} z values")
    meta = dict(stack.meta or {})
    name = name or stack.name or "Optimized_part"
    source_stl = source_stl if source_stl is not None else (meta.get("source") or None)
    scale_note = str(meta.get("scale_note", "") or "")
    repairs = list(meta.get("repairs", []) or []) if mesh is not None else []
    ztol = float(meta.get("z_tol_layers", 1e-3) or 1e-3)
    T: dict[str, float] = {}
    t_all = t0 = time.perf_counter()
    notes: list[str] = [] if mesh is not None else [SECTIONS_NOTE]
    w = resolve_workers(workers)
    from .workmeter import metering_active
    if metering_active():                        # a slice an optimizer run meters runs its layers in this process,
        w = 1                                    # so every count is made here: the same counts whatever `workers`
    n = stack.n_layers
    if n == 0:
        res = _empty_result(mesh, profile, name, passes, cal_box_mm, source_stl, scale_note, repairs,
                            notes + ["nothing to slice: the stack has no layers"], T)
        rp.done("done: nothing to slice (no layers)")
        return res
    pool = LazyPool(w) if w > 1 else None
    try:
        stats: dict = {}
        rp.begin("slice", f"preparing {n:,} layers from the design sections at {profile.layer_height_um:g} µm "
                          "[ASSUMED layer height] (no mesh slicing)")
        layers = _sections_to_layers(stack, profile, stats, rp)
        rp.work.layers_from_sections = len(layers)
        if mesh is not None:                     # the cut's open contours (an unmodified stack of that mesh)
            for key, v in (meta.get("slice_stats") or {}).items():
                if key in ("open_contours", "layers_with_open_contours", "first_open_plane"):
                    stats[key] = v
        T["slice"] = time.perf_counter() - t0
        from .optimize.stack import layer_geometry
        design = {}
        for k in range(n):
            g = layer_geometry(stack, k)
            if g is not None and not g.is_empty:
                design[k] = g
        st = _classify_stage(layers, stats, profile, rp, T, notes, mesh, pool, name=name, passes=passes,
                             cal_box_mm=cal_box_mm, source_stl=source_stl, scale_note=scale_note,
                             square_fillets=square_fillets, thin=thin, growth=growth, edge=edge, fill=fill,
                             extra_columns=_pillar_columns(stack, profile), design=design,
                             keep_open=meta.get("keep_open"), traced=meta.get("traced"), no_strut=meta.get("no_strut"))
    except BaseException:
        if pool is not None:
            pool.cancel()
            pool.close(wait=False)
        raise
    if pool is not None:
        pool.close(wait=True)
        notes += [n_ for n_ in pool.notes if n_ not in notes]
        if pool.used_by:
            T["pool_start"] = float(pool.t_start or 0.0)
    result_mesh = mesh
    if result_mesh is None and with_mesh:
        from .optimize.stack import stack_to_mesh
        try:
            result_mesh = stack_to_mesh(stack)
        except Exception as exc:                 # the 3D view only; never fatal
            notes.append(f"stack mesh failed ({exc.__class__.__name__}: {exc})")
    return _finish_result(st, profile, rp, T, notes, repairs, mesh, result_mesh, scale_note=scale_note, thin=thin,
                          growth=growth, order=order, w=w, pool=pool, ztol=ztol, z_scale=None, t_all=t_all,
                          deposit_support=deposit_support, deposit_support_fast=deposit_support_fast)


def _flag_line(flags) -> str:
    c = summarize(flags)
    fails = sum(v for k, v in c.items() if k.startswith("fail"))
    warns = sum(v for k, v in c.items() if k.startswith("warn"))
    return f"FAIL {fails} WARN {warns}"


def slice_stl(path, profile: ProcessProfile, *, name: Optional[str] = None,
              progress: Optional[ProgressCallback] = None, cancel: Optional[CancelToken] = None,
              workers: Optional[int] = None, pose=None, **kw) -> SliceResult:
    """Run the whole pipeline on an STL (or any mesh file trimesh reads). kwargs as `slice_mesh_obj`.

    v1.6 (D8): ``pose`` (an `orient.Pose`, given only when the user asked: ``--orient best`` or the app's *Turn
    it*) turns the mesh as loaded before anything else; the summary's notes and the .lsp header say which turn.  None
    (the default) is the as-loaded path, unchanged."""
    from .io.stl import load_mesh
    path = Path(path)
    rp = _Reporter(progress, cancel)
    rp.start_heartbeat()
    try:
        t0 = time.perf_counter()
        rp.begin("load", f"loading {path.name}")
        mesh = load_mesh(path)                  # FileNotFoundError / ValueError (empty, unreadable) — A4
        if pose is not None:
            mesh.apply_transform(pose.matrix())
        t_load = time.perf_counter() - t0
        rp.end(f"loaded {path.name}: {len(mesh.faces):,} faces in {_fmt_s(t_load)}")
        with stop_scope(cancel):                # the user's stop reaches the steps handed no cancel (`poll`)
            res = slice_mesh_obj(mesh, profile, name=name or path.stem, source_stl=path.name, progress=progress,
                                 cancel=cancel, workers=workers, _reporter=rp, **kw)
    finally:
        rp.stop_heartbeat()
    res.timings = {"load": t_load, **res.timings}
    if "pipeline_total" in res.timings:
        res.timings["total"] = t_load + res.timings["pipeline_total"]
    if pose is not None:
        from .orient import header_line
        res.notes.append(header_line(pose))
        res.plan.extra_header.append(header_line(pose))
    return res
