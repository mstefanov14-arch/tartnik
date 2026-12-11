"""
ajslice.progress — shared contract for live progress, cancelling, slice estimates, scale suggestions and
per-layer printability status (v0.3 interface freeze, 2026-10-24, parent session).

Implemented by the pipeline (`ajslice.pipeline`): `estimate_slice`, `suggest_scale`, the `progress=` / `cancel=` /
`workers=` keywords of `slice_mesh_obj` / `slice_stl`, `SliceResult.layer_status()` and `SliceResult.failure_ranges()`.
Consumed by the Streamlit app, the CLI and the CLI console. Do not change names or fields here without the parent;
adding optional fields with defaults is fine.

process rule: auto-scale suggestion = the existing minimum-printable-scale tool; the preview window shows a SAMPLE of
layers, but the verdict and the layer-status strip come from the FULL slice; ask before slicing more than
LAYER_CONFIRM layers or an estimated SECONDS_CONFIRM seconds.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

LAYER_CONFIRM = 3000          # ask the user before slicing more layers than this (process rule)
SECONDS_CONFIRM = 120.0       # ... or when the estimate exceeds this many seconds (process rule)
PREVIEW_SAMPLE_LAYERS = 100   # layers drawn in the preview window (the verdict uses all layers)

# Stage names, in pipeline order. Consumers show them; they must not depend on any stage being present.
STAGES = ("load", "repair", "scale", "slice", "classify", "checks", "support", "overhang", "report", "done")


@dataclass
class ProgressEvent:
    stage: str                       # one of STAGES
    message: str                     # one human-readable line, e.g. "slicing layer 420/1800 (23 %)"
    fraction: Optional[float] = None # overall progress 0..1 when known
    k: Optional[int] = None          # layer index for per-layer events
    n_layers: Optional[int] = None
    elapsed_s: float = 0.0
    eta_s: Optional[float] = None    # estimated seconds left, when known
    preview: Any = None              # optional: list[shapely Polygon] of the layer just sliced (for a thumbnail)
    units_done: Optional[int] = None  # per-layer events: layers of this step done ...
    units_total: Optional[int] = None  # ... of the layers this step will do
    work: Optional["WorkCounts"] = None  # the final ("done") event: the work the run did


@dataclass
class WorkCounts:
    """Counts of the work a slice did (the same on every run of the same input, whatever `workers`, the machine or
    its load; `SliceResult.work`, `summary()["work"]`).  Tests assert these instead of seconds."""
    layers_cut: int = 0              # planes cut from the mesh (slice stage; 0 for a section stack)
    layers_from_sections: int = 0    # layers prepared from a section stack (`slice_sections`; 0 for a mesh)
    layers_classified: int = 0       # layers through classify's per-layer pass
    contours_classified: int = 0     # contours handed to classify
    layers_rule_checked: int = 0     # layers of the plan the rule checks ran on
    layers_support_checked: int = 0  # layers the SUPPORT check judged (layer 0 and layers with nothing to check skip)
    deposits_support_checked: int = 0  # deposits the SUPPORT check judged (`SupportReport.n_checked`)
    support_refine_calls: Optional[int] = None  # calls of the SUPPORT check's refinement path; None = no check ran

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


ProgressCallback = Callable[[ProgressEvent], None]


class Cancelled(Exception):
    """Raised inside the pipeline when the user cancels; nothing is written."""


def user_stop(cancel):
    """The part of `cancel` that is the user's stop (Cancel, Ctrl-C, a stop signal), without a chain's time / work /
    memory budget: an optimizer budget (`optimize.candidates._Budget`) gives its user's cancel; anything else is
    the user's already.  None stays None."""
    while cancel is not None and hasattr(cancel, "user_stop_of"):
        nxt = cancel.user_stop_of()
        if nxt is cancel:
            break
        cancel = nxt
    return cancel


def stop_requested(cancel) -> bool:
    """True when the user asked to stop (see `user_stop`); never looks at a budget, a clock or a counter."""
    c = user_stop(cancel)
    if c is None:
        return False
    if hasattr(c, "cancelled"):
        return bool(c.cancelled)
    return bool(c()) if callable(c) else False


class StopNow(BaseException):
    """The user's stop, raised by a stop point inside a `stop_scope`.  Not an `Exception`: no "never fatal" handler
    (``except Exception``) on its way out swallows it and goes on with a step half done; the outermost scope turns it
    into `Cancelled` (what every caller of the pipeline and the optimizer expects)."""


def stop_point(cancel) -> None:
    """A stop point between two units of work that are already separate (a layer, a piece, a repair round): raises
    when the user asked to stop (`StopNow` inside a `stop_scope`, else `Cancelled`), and does nothing else — it
    decides no result (no clock, no budget, no counter), so a run that is not stopped is the same with or without it
    (1.8 wave 3, FOLLOWUPS W2)."""
    if stop_requested(cancel):
        if getattr(_SCOPE, "c", None) is not None:
            raise StopNow("stopped by the user")
        raise Cancelled("stopped by the user")


# The user's stop of the run this thread is working for (`stop_scope`), seen by `poll()` in steps that are handed no
# cancel of their own: a slice's per-layer passes, a check slice or a local repair inside the optimizer.
_SCOPE = threading.local()


class stop_scope:
    """``with stop_scope(cancel):`` — `poll()` inside the block (this thread, nested calls included) raises once the
    user's stop in `cancel` is asked (`user_stop`: never a budget).  A block given no cancel keeps the scope it is in
    (a slice without a cancel, inside a run that has one, is stopped with the run).  The outermost scope turns the
    stop (`StopNow`) into `Cancelled` as it leaves."""

    def __init__(self, cancel) -> None:
        self.c = user_stop(cancel)
        self.prev = None

    def __enter__(self):
        self.prev = getattr(_SCOPE, "c", None)
        if self.c is not None:
            _SCOPE.c = self.c
        return self

    def __exit__(self, et, ev, tb) -> bool:
        _SCOPE.c = self.prev
        if et is not None and issubclass(et, StopNow) and self.prev is None:
            raise Cancelled("stopped by the user") from None
        return False


def poll() -> None:
    """A stop point for a step handed no cancel: `stop_point` of the scope's user stop (`stop_scope`); outside a
    scope it does nothing."""
    c = getattr(_SCOPE, "c", None)
    if c is not None and stop_requested(c):
        raise StopNow("stopped by the user")


class _ScopeStop:
    """A cancel for a step that takes one (``cancel=`` with ``check()``) and that the pipeline hands none: `poll`."""

    @property
    def cancelled(self) -> bool:
        c = getattr(_SCOPE, "c", None)
        return c is not None and stop_requested(c)

    def check(self) -> None:
        poll()

    def __call__(self) -> bool:
        return self.cancelled


#: the one `_ScopeStop` (it holds nothing: the stop is the thread's scope)
SCOPE_STOP = _ScopeStop()


class CancelToken:
    """Thread-safe cancel flag. The pipeline calls `check()` between layers and between stages."""

    def __init__(self) -> None:
        self._ev = threading.Event()

    def cancel(self) -> None:
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()

    def check(self) -> None:
        if self._ev.is_set():
            raise Cancelled("slicing cancelled by the user")


@dataclass
class SliceEstimate:
    n_layers: int
    height_mm: float                 # build height after scaling
    scale: float                     # uniform scale applied to the mesh as loaded
    est_seconds: Optional[float]     # whole pipeline, from timing `sample_layers` layers (None if not timed)
    sample_layers: int = 0
    seconds_per_layer: Optional[float] = None
    workers: int = 1
    needs_confirmation: bool = False # n_layers > LAYER_CONFIRM or est_seconds > SECONDS_CONFIRM
    notes: list[str] = field(default_factory=list)


@dataclass
class ScaleSuggestion:
    scale: Optional[float]           # None when no scale reaches the survive fraction
    height_mm: Optional[float]
    n_layers: Optional[int]          # at the profile's layer height
    method: str = "min-printable-scale: smallest uniform scale at which >= 95 % of contour area survives the min trace"
    survive_fraction: float = 0.95
    report: Any = None               # slicer.scale.ScaleReport
    notes: list[str] = field(default_factory=list)


@dataclass
class LayerStatus:
    k: int
    z_mm: float
    severity: str                    # "ok" | "info" | "warn" | "fail" — worst flag on this layer
    codes: tuple[str, ...] = ()      # distinct WARN/FAIL codes on this layer (e.g. ("SUPPORT", "ANGLE"))
    n_flags: int = 0


@dataclass
class FailureRange:
    k0: int                          # first layer (inclusive)
    k1: int                          # last layer (inclusive)
    z0_mm: float
    z1_mm: float
    severity: str                    # worst severity in the range
    codes: tuple[str, ...] = ()
    n_layers: int = 0


def sample_layers(n_layers: int, n: int = PREVIEW_SAMPLE_LAYERS, must_include: tuple[int, ...] = ()) -> list[int]:
    """Evenly spaced layer indices for the preview window (first and last always included), plus `must_include`
    (e.g. the first layer of every failure range), sorted and de-duplicated."""
    if n_layers <= 0:
        return []
    if n_layers <= n:
        base = list(range(n_layers))
    else:
        step = (n_layers - 1) / (n - 1)
        base = sorted({round(i * step) for i in range(n)})
    extra = [k for k in must_include if 0 <= k < n_layers]
    return sorted(set(base) | set(extra))
