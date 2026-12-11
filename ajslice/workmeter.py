"""The optimizer's work meter: a count of the work a run has done that is the same on every machine.

The optimizer's limits (a design's budget, the run's aim, the joint size search) were seconds of CPU or of the wall
clock, so a slower or busier machine was offered other designs.  With ``optimize(budget="work")`` every such limit
reads this meter instead: work units the run's own steps add (`count`), converted to *reference seconds* by
`WORK_UNITS_PER_S`, so every limit keeps its number of seconds and means the same work on any machine.  With the
default ``budget="time"`` nothing here decides anything: the meter only counts (`Candidates.work`, a report).

What counts (every one a number the step already produces, never a clock):

* each slice of a design (`pipeline.slice_sections`, the repair's re-slices included): the contours classify was
  handed (`WorkCounts.contours_classified`), the layers prepared (`WorkCounts.layers_from_sections`) and the vertices
  of their sections;
* each layer `stack.stack_to_mesh` meshes (the 3D view, the pins' trial meshes);
* each repair round (`repair._round`) and the vertices of the design it searches.

The meter is per thread: a run counts only what its own thread does (the app's other slices never count), and a block
the run does not count (the hand-over of a design to its caller) runs inside `paused`.
"""
from __future__ import annotations

import contextlib
import threading
from typing import Callable, Optional

#: the two ways a limit of the optimizer is measured: "time" (CPU / wall seconds, as before; the default) or
#: "work" (this meter: the same on every machine)
BUDGETS = ("time", "work")
DEFAULT_BUDGET = "time"

#: work units per kind of step [ASSUMED] (docs/v1.8/WORK_BUDGET_CALIBRATION.md): one unit = one microsecond of CPU on
#: the reference machine, each count weighted by its fitted cost.  Package E3 (2026-12-02) fitted the weights by
#: non-negative least squares of relative error on 98 step groups (load, design-element redesign, chains, final
#: checks) of 45 calibration runs (budget "time", the meter counting): the 40 linked runs, SYNTH_v170_chain3_tilt20 at
#: 450 µm (300-LFP), the Eiffel fixture at 750 µm (300-LFP), user/process articulated manta at 350 µm (300, 300-LFP) and
#: user/process Benchy at 500 µm (300).  History: package D1 (2026-11-30) used {section_vertices: 1, every other count: 0}
#: with WORK_UNITS_PER_S = 7,920 (8 synthetic runs); on the E3 set that gave one work-second = 0.23-1.04 CPU s per run.
WORK_WEIGHTS = {
    "contours_classified": 5570.0,  # a contour handed to classify, in a slice of a design
    "layers_sliced": 3600.0,        # a layer prepared from a design's sections
    "section_vertices": 0.0,        # a vertex of the sections of a slice of a design (D1's unit; now a report)
    "mesh_layers": 0.0,             # a layer meshed by stack_to_mesh
    "repair_rounds": 0.0,           # a round of the repair (its search for additions)
    "repair_vertices": 0.0,         # a vertex of the design a repair round searches
    "slice_input_vertices": 76.0,   # a vertex of the sections a slice of a design is handed
    "layer_pass_vertices": 0.0,     # a vertex of a section through classify's layer pass (computed, not reused)
    "medial_points": 105.0,         # a boundary point of a thin wall's centreline search (its Voronoi diagram)
    "mesh_vertices": 0.0,           # a vertex of the sections stack_to_mesh meshes
    "op_vertices": 65.0,            # a vertex of the design an operator of a chain is handed
}
#: work units that stand for one second of CPU on the reference machine [ASSUMED] — the build machine of 2026-12-02
#: (two shared cores): the weights above are microseconds, so 10**6.  On the calibration runs one second of work was
#: 0.54-1.35 CPU s per run and 0.44-1.48 per step group (WORK_BUDGET_CALIBRATION.md §3): NOT within ±20 %.
WORK_UNITS_PER_S = 1_000_000.0

_tls = threading.local()


class _Run:
    __slots__ = ("budget", "units", "parts", "paused")

    def __init__(self, budget: str) -> None:
        self.budget = budget
        self.units = 0.0
        self.parts: dict = {k: 0 for k in WORK_WEIGHTS}
        self.paused = 0


def _run() -> Optional[_Run]:
    return getattr(_tls, "run", None)


@contextlib.contextmanager
def metering(budget: str = DEFAULT_BUDGET):
    """The block is one optimizer run on this thread: a fresh meter (a run inside a run keeps the outer one)."""
    if budget not in BUDGETS:
        raise ValueError(f"budget must be one of {BUDGETS} (got {budget!r})")
    outer = _run()
    if outer is not None:
        yield outer
        return
    _tls.run = r = _Run(budget)
    try:
        yield r
    finally:
        _tls.run = None


@contextlib.contextmanager
def paused():
    """A block whose work the run does not count (the hand-over of a scored design to the caller)."""
    r = _run()
    if r is not None:
        r.paused += 1
    try:
        yield
    finally:
        if r is not None:
            r.paused -= 1


def count(part: str, n: float = 1) -> None:
    """Add ``n`` of ``part`` to this thread's run (nothing when no run is metering)."""
    r = _run()
    if r is None or r.paused or not n:
        return
    r.parts[part] = r.parts.get(part, 0) + n
    r.units += WORK_WEIGHTS.get(part, 0.0) * n


def count_slice(work, layers=None) -> None:
    """One finished slice (`progress.WorkCounts`; ``layers`` = its `SliceLayer`s, whose polygons' vertices count)."""
    r = _run()
    if r is None or r.paused:
        return
    count("contours_classified", int(getattr(work, "contours_classified", 0) or 0))
    count("layers_sliced", int(getattr(work, "layers_from_sections", 0) or 0)
          + int(getattr(work, "layers_cut", 0) or 0))
    if layers is not None:
        count("section_vertices", vertices(p for L in layers for p in (getattr(L, "polygons", None) or ())))


def count_geoms(part: str, geoms) -> None:
    """Add the vertices of ``geoms`` to ``part`` (nothing is computed when no run is metering)."""
    if metering_active():
        count(part, vertices(geoms))


def vertices(geoms) -> int:
    """The vertices of the geometries (shapely's count of coordinates; None and empty ones count 0)."""
    import numpy as np
    import shapely
    g = [x for x in geoms if x is not None]
    if not g:
        return 0
    return int(np.sum(shapely.get_num_coordinates(np.asarray(g, dtype=object))))


def metering_active() -> bool:
    """True inside a run that counts (not paused)."""
    r = _run()
    return r is not None and not r.paused


def budget() -> str:
    """The run's budget ("time" outside a run)."""
    r = _run()
    return r.budget if r is not None else DEFAULT_BUDGET


def units() -> float:
    """Work units this thread's run has counted so far (0 outside a run)."""
    r = _run()
    return r.units if r is not None else 0.0


def parts() -> dict:
    """A copy of the run's counts per kind of step."""
    r = _run()
    return dict(r.parts) if r is not None else {}


def work_seconds() -> float:
    """The run's work in reference seconds (units / WORK_UNITS_PER_S): the clock of every limit under "work"."""
    return units() / WORK_UNITS_PER_S


def clock(time_clock: Callable[[], float]) -> Callable[[], float]:
    """The clock a limit reads: ``time_clock`` (process_time, perf_counter …) under "time", `work_seconds` under
    "work".  A limit written in seconds keeps its number either way."""
    return work_seconds if budget() == "work" else time_clock


def by_work() -> bool:
    return budget() == "work"


__all__ = ["BUDGETS", "DEFAULT_BUDGET", "WORK_UNITS_PER_S", "WORK_WEIGHTS", "budget", "by_work", "clock", "count",
           "count_geoms", "count_slice", "metering", "metering_active", "parts", "paused", "units", "vertices", "work_seconds"]
