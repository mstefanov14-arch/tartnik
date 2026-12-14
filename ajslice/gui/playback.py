"""
ajslice.gui.playback — the layer "print" playback, Qt-free (v1.0; docs/PLAN_v1.0.md §3 B).

The speed is one uniform constant: this is not a physics simulation.

* `sequence(plan, k, ...)` — the layer's features in print order with the travel between them:
  `preview.coverage.deposition_sequence(plan, k)` (bead widths per layer count, reversed / rotated paths,
  repeats, extra / left-out drops).  A build without it (the function raises NotImplementedError) gets the order the
  .lsp writes (`lisp.order.layer_entities`, the 2D view's print-order overlay), beads at the profile's printed line
  width and drops as their printed disc, Ø 2·(stroke / 2 + ArcR − droplet / 2) (v1.5 E2) — said in `source` ("approximate widths").
* `Timeline(strokes)` — the strokes as ONE arc-length line (µm): the marker sits at distance `s` along it.  The view
  advances `s` by the same amount every tick (one constant on-screen speed × a multiplier); a drop has no length (it
  appears when the marker reaches it); travel moves at the same speed as printing.
* `coverage(plan, k)` — `preview.coverage.layer_coverage` → display rings in µm, or the reason it is not available.

Units: plans in mm; everything here is µm (the 2D view's units).
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

#: the marker's on-screen speed at ×1, px per second (ours) — a display rate, not the machine's scan speed
PRINT_PX_PER_S = 240.0
#: the playback tick (ms): every tick moves the marker the same distance
TICK_MS = 33
#: the speed multipliers offered (×1 = PRINT_PX_PER_S) — v1.1 A4: ×0.5 … ×16
SPEEDS = (0.5, 1, 2, 4, 8, 16)
#: v1.1 A4: when a frame takes longer than a tick (a slow 3D pane), the clock catches up — up to this many ticks in one
#: frame — so the playback keeps ONE speed in wall time and drops frames instead of falling behind
MAX_CATCHUP_TICKS = 30
SOURCE_COVERAGE = "preview.coverage.deposition_sequence"
SOURCE_FALLBACK = "lisp.order (the .lsp print order; approximate widths — preview.coverage not in this build)"


@dataclass
class PStroke:
    """One stroke in µm (display units)."""
    index: int
    kind: str                       # "path" | "drop" | "travel"
    feature_id: str
    pts: np.ndarray                 # (N, 2) µm; a drop: [centre]
    width_um: float                 # bead width / drop diameter; 0 for travel
    length_um: float = 0.0
    cum: Optional[np.ndarray] = None   # cumulative length at each point (µm), from 0

    def __post_init__(self) -> None:
        pts = np.asarray(self.pts, dtype=float).reshape(-1, 2)
        self.pts = pts
        if len(pts) >= 2:
            seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            self.cum = np.concatenate([[0.0], np.cumsum(seg)])
            self.length_um = float(self.cum[-1])
        else:
            self.cum = np.zeros(len(pts))
            self.length_um = 0.0

    def point_at(self, d: float) -> tuple[float, float]:
        """The point at distance d along the stroke (clamped)."""
        if len(self.pts) == 0:
            return (0.0, 0.0)
        if len(self.pts) == 1 or d <= 0:
            return (float(self.pts[0, 0]), float(self.pts[0, 1]))
        if d >= self.length_um:
            return (float(self.pts[-1, 0]), float(self.pts[-1, 1]))
        j = int(np.searchsorted(self.cum, d, side="right")) - 1
        j = max(0, min(j, len(self.pts) - 2))
        seg = self.cum[j + 1] - self.cum[j]
        t = 0.0 if seg <= 0 else (d - self.cum[j]) / seg
        a, b = self.pts[j], self.pts[j + 1]
        return (float(a[0] + (b[0] - a[0]) * t), float(a[1] + (b[1] - a[1]) * t))

    def partial(self, d: float) -> np.ndarray:
        """The stroke's points up to distance d (the marker's end point last)."""
        if len(self.pts) <= 1:
            return self.pts.copy()
        if d >= self.length_um:
            return self.pts.copy()
        j = int(np.searchsorted(self.cum, d, side="right"))
        head = self.pts[:max(1, j)]
        return np.vstack([head, np.asarray(self.point_at(d))[None, :]])


def from_strokes(strokes: Sequence[Any]) -> list[PStroke]:
    """Contract `preview.coverage.Stroke`s (mm) → PStrokes (µm)."""
    out = []
    for i, s in enumerate(strokes or ()):
        pts = np.asarray(getattr(s, "points", None) if getattr(s, "points", None) is not None else [], dtype=float)
        pts = pts.reshape(-1, 2) * 1000.0
        out.append(PStroke(index=int(getattr(s, "index", i)), kind=str(getattr(s, "kind", "path")), feature_id=str(getattr(s, "feature_id", "")),
                           pts=pts, width_um=float(getattr(s, "width_mm", 0.0) or 0.0) * 1000.0))
    return out


def _fallback_bead_um(pd: Any, pf: Any, k: int, lw_um: float) -> float:
    """The bead width µm of path `pf` on layer k for the fallback order: the bead at the stack height under it
    (`coverage.bead_layers`) when the profile has a width table, else (or when that cannot be read) the line width."""
    if pf is None or not pd.profile.width_table():
        return lw_um
    try:
        from ..model import bead_width_at_mm
        from ..preview.coverage import bead_layers
        return float(bead_width_at_mm(pd.profile, bead_layers(pd.plan, pf, k))) * 1000.0
    except Exception:                              # the fallback must draw even when the coverage module cannot
        return lw_um


def fallback_strokes(pd: Any, k: int) -> list[PStroke]:
    """The .lsp print order of layer k (`viewdata.PlanData.order` → `lisp.order.layer_entities`, the head carried from
    layer k − 1) as strokes: travel to each entity, paths expanded (bulges sampled), Arcs as drops of Ø 2·(stroke / 2 + ArcR − droplet / 2)
    (v1.5 E2); bead
    width = the bead at the stack height under each path (`coverage.bead_layers`) with a width table, else the
    profile's printed line width."""
    from ..preview.frames import bulge_arc_points
    o = pd.order(k)
    lw = float(pd.profile.line_width_mm) * 1000.0
    out: list[PStroke] = []
    cur = np.asarray(o["from_xy"], dtype=float)
    for e in o["entities"]:
        st = np.asarray(e.start, dtype=float) * 1000.0
        if np.hypot(*(st - cur)) > 1e-9:
            out.append(PStroke(len(out), "travel", "", np.vstack([cur, st]), 0.0))
        fid = str(getattr(getattr(e, "path", None), "id", "") or getattr(getattr(e, "col", None), "id", "") or "")
        if e.kind == "arc":
            c = np.array([[e.cx, e.cy]], dtype=float) * 1000.0
            from ..model import printed_arc_radius_mm           # v1.5 E2: the one printed size of an Arc
            out.append(PStroke(len(out), "drop", fid, c,
                               2.0 * printed_arc_radius_mm(float(e.r), float(pd.profile.droplet_mm),
                                                           pd.profile.arc_stroke_mm) * 1000.0))
            cur = np.asarray(e.end, dtype=float) * 1000.0
            continue
        verts = [tuple(v) for v in (e.vertices or [])]
        bul = list(e.bulges or [0.0] * len(verts))
        segs = list(range(len(verts) - 1)) + ([len(verts) - 1] if e.closed and len(verts) > 2 else [])
        pieces = []
        for i in segs:
            j = (i + 1) % len(verts)
            arc = bulge_arc_points(verts[i], verts[j], float(bul[i] if i < len(bul) else 0.0))
            pieces.append(arc if not pieces else arc[1:])
        pts = (np.vstack(pieces) if pieces else np.asarray(verts, dtype=float).reshape(-1, 2)) * 1000.0
        out.append(PStroke(len(out), "path", fid, pts, _fallback_bead_um(pd, getattr(e, "path", None), k, lw)))
        cur = pts[-1] if len(pts) else st
    return out


def sequence(plan: Any, k: int, pd: Any = None) -> tuple[list[PStroke], str, Optional[str]]:
    """(strokes in µm, source, error) of layer k: preview.coverage when this build has it, else the .lsp order."""
    try:
        from ..preview.coverage import deposition_sequence
        return from_strokes(deposition_sequence(plan, int(k))), SOURCE_COVERAGE, None
    except NotImplementedError:
        pass
    except Exception as exc:                       # a broken coverage build: the playback still works, said so
        err = f"{exc.__class__.__name__}: {exc}"
        if pd is not None:
            return fallback_strokes(pd, k), SOURCE_FALLBACK, err
        raise
    if pd is None:
        from .viewdata import PlanData
        pd = PlanData(plan, ())
    return fallback_strokes(pd, k), SOURCE_FALLBACK, None


class Timeline:
    """Strokes laid end to end on one arc-length axis s ∈ [0, total] (µm).  Constant speed = the same Δs per tick."""

    def __init__(self, strokes: Sequence[PStroke]) -> None:
        self.strokes = list(strokes)
        self.starts: list[float] = []
        s = 0.0
        for st in self.strokes:
            self.starts.append(s)
            s += st.length_um
        self.total = s
        # "step one feature": the end of every printed stroke (path or drop)
        self.feature_ends = [self.starts[i] + st.length_um for i, st in enumerate(self.strokes)
                             if st.kind in ("path", "drop")]
        self.n_features = len(self.feature_ends)

    def index_at(self, s: float) -> int:
        """The stroke the marker is on at s (a zero-length stroke at s counts as reached — it is done)."""
        if not self.strokes:
            return -1
        s = min(max(s, 0.0), self.total)
        i = bisect.bisect_right(self.starts, s) - 1
        return max(0, min(i, len(self.strokes) - 1))

    def done_count(self, s: float) -> int:
        """How many strokes are complete at s (drops at or before s are complete)."""
        n = 0
        for i, st in enumerate(self.strokes):
            if self.starts[i] + st.length_um <= s + 1e-9:
                n = i + 1
            else:
                break
        return n

    def features_done(self, s: float) -> int:
        return bisect.bisect_right(self.feature_ends, s + 1e-9)

    def marker(self, s: float) -> Optional[tuple[float, float]]:
        if not self.strokes:
            return None
        s = min(max(s, 0.0), self.total)
        i = self.index_at(s)
        st = self.strokes[i]
        return st.point_at(s - self.starts[i])

    def next_feature_end(self, s: float) -> float:
        """The end of the next printed feature after s (the "step one feature" target)."""
        i = bisect.bisect_right(self.feature_ends, s + 1e-6)
        return self.feature_ends[i] if i < len(self.feature_ends) else self.total

    def partial(self, s: float) -> tuple[int, Optional[np.ndarray]]:
        """(index of the stroke in progress, its printed part) at s; (−1, None) when none is in progress."""
        n = self.done_count(s)
        if n >= len(self.strokes):
            return -1, None
        st = self.strokes[n]
        d = s - self.starts[n]
        if d <= 0 or st.length_um <= 0:
            return n, None
        return n, st.partial(d)


def step_um(um_per_px: float, speed: float = 1.0, tick_ms: int = TICK_MS) -> float:
    """The distance the marker moves in one tick: PRINT_PX_PER_S × speed on screen, in µm at the view's scale."""
    return PRINT_PX_PER_S * float(speed) * (tick_ms / 1000.0) * float(um_per_px)


def nearest_speed(mult: float) -> float:
    """The offered multiplier closest to `mult` (×64 from v1.0 → ×16)."""
    m = float(mult)
    return min(SPEEDS, key=lambda v: (abs(math.log(max(m, 1e-6)) - math.log(v)), v))


def ticks_due(elapsed_s: float, tick_ms: int = TICK_MS) -> int:
    """v1.1 A4, the shared clock: how many ticks of motion are due after `elapsed_s` of wall time — at least one, at
    most MAX_CATCHUP_TICKS (a frame that came late moves the marker further: frames drop, the speed holds)."""
    n = int(round(max(0.0, float(elapsed_s)) * 1000.0 / float(tick_ms)))
    return max(1, min(MAX_CATCHUP_TICKS, n))


def layer_signature(strokes: Sequence[PStroke]) -> int:
    """What a layer prints, as one hash: its printed strokes (kind, width, points to 0.1 µm) — travel is left out (the
    move from the previous layer's last feature differs).  Equal signatures = identical layers ("skip repeated
    layers": a run of them plays once, then jumps)."""
    items = []
    for st in strokes:
        if st.kind == "travel":
            continue
        pts = np.round(np.asarray(st.pts, dtype=float), 1)
        items.append((st.kind, round(float(st.width_um), 1), pts.tobytes()))
    return hash(tuple(items))


def frame_schedule(layers: Sequence[tuple[int, float]], step: float) -> list[tuple[int, float]]:
    """The frames of a playback over several layers — [(k, s_um)] — at ONE speed (`step` µm per frame, carried over
    from one layer into the next); each layer ends on a frame with it complete.  `layers` = [(k, total_um)] in play
    order (skipped repeats already left out).  The same clock as the live playback (Save as video)."""
    out: list[tuple[int, float]] = []
    step = float(step)
    if step <= 0:
        raise ValueError("step must be > 0")
    carry = 0.0
    for k, total in layers:
        total = float(total)
        s = carry
        while s < total - 1e-9:
            out.append((int(k), s))
            s += step
        out.append((int(k), total))                       # the layer complete
        carry = max(0.0, s - total)
    return out


# --------------------------------------------------------------------------- #
# coverage → display
# --------------------------------------------------------------------------- #
def _rings_um(geom: Any) -> list:
    from .viewdata import polys_of
    out = []
    for poly in polys_of(geom):
        try:
            rings = [np.asarray(poly.exterior.coords) * 1000.0] + [np.asarray(r.coords) * 1000.0
                                                                    for r in poly.interiors]
        except Exception:
            continue
        out.append(rings)
    return out


@dataclass
class CoverageView:
    available: bool
    coverage: Optional[float] = None
    largest_gap_um: Optional[float] = None
    gap_area_um2: Optional[float] = None
    gaps: list = field(default_factory=list)      # [[exterior, *holes]] µm
    spill: list = field(default_factory=list)
    overlap: list = field(default_factory=list)
    reason: str = ""
    notes: list = field(default_factory=list)

    def chip(self) -> str:
        if not self.available:
            return self.reason or "coverage not available in this build"
        gap = float(self.largest_gap_um or 0.0)
        return f"Coverage {float(self.coverage or 0.0):.1%}" + (f" · largest gap {gap:,.0f} µm" if gap > 0 else
                                                                 " · no gaps")

    def status(self) -> str:
        if not self.available:
            return "info"
        return "warn" if float(self.largest_gap_um or 0.0) > 0 else "ok"


def coverage(plan: Any, k: int) -> CoverageView:
    """`preview.coverage.layer_coverage(plan, k)` for the overlay, or why it is not available."""
    try:
        from ..preview.coverage import layer_coverage
        lc = layer_coverage(plan, int(k))
    except NotImplementedError:
        return CoverageView(False, reason="coverage not available in this build")
    except Exception as exc:
        return CoverageView(False, reason=f"coverage failed ({exc.__class__.__name__}: {exc})")
    return CoverageView(True, coverage=float(lc.coverage), largest_gap_um=float(lc.largest_gap_um or 0.0),
                        gap_area_um2=float(getattr(lc, "gap_area_um2", 0.0) or 0.0), gaps=_rings_um(lc.gaps),
                        spill=_rings_um(lc.spill), overlap=_rings_um(lc.overlap),
                        notes=list(getattr(lc, "notes", None) or []))


__all__ = ["PStroke", "Timeline", "sequence", "fallback_strokes", "from_strokes", "coverage", "CoverageView",
           "step_um", "nearest_speed", "ticks_due", "layer_signature", "frame_schedule", "PRINT_PX_PER_S", "TICK_MS",
           "SPEEDS", "MAX_CATCHUP_TICKS", "SOURCE_COVERAGE", "SOURCE_FALLBACK"]
