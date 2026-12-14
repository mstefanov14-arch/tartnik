"""
ajslice.preview.frames — in-memory layer-sweep renderer for a BuildPlan.

Every frame is drawn with the matplotlib Agg backend straight into a PNG byte
string.  Nothing touches the disk except :meth:`LayerSweep.save`, which the
user must call explicitly (SPEC rule 5).

Conventions
-----------
* Geometry is in mm (model units); z is reported in µm in titles.
* A column at layer k is drawn as a circle outline of ``radius_mm`` at
  ``center_at(k)``; its colour is the worst ANGLE / OVERLAP / CLEARANCE /
  CONVERGE / SUPPORT flag that touches that column at that layer (green ok /
  amber warn / red fail).  Pairwise flags name both columns in
  ``Flag.feature_ids``.  A path feature (wall / outline / fill) named by a WARN or
  FAIL flag at its layer (e.g. SUPPORT on a bowl wall) is drawn amber / red
  instead of its kind colour.
* PathFeature bulge segments are rendered as true arcs (12 points per 90°).
* Axes are fixed to the plan bounding box (+ margin) so a slider sweep does
  not jump between frames.
* v0.3: every WARN / FAIL flag of layer k is marked with an × in its colour and
  labelled with its code (at the flag's xy, else at the feature it names); the
  layer below (k−1) is drawn as a distinct dashed ghost so a failing deposit can
  be compared with what it should sit on; the frame title carries the layer's
  status (from ``progress.LayerStatus`` when given, else from the flags).
  :func:`status_strip_png` draws the layer-status strip, :func:`polygons_png`
  the thumbnail of the layer the pipeline sliced last.
"""
from __future__ import annotations

import io
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ..model import BuildPlan, Column, PathFeature, Severity
from ..model import ANGLE_EPS_DEG

# --------------------------------------------------------------------------- #
# palette — v0.5.0: the CMU tokens of ajslice/ui/theme.py (docs/UI_DESIGN_BRIEF.md v2 §5.1), dark: the views sit
# on the same Black as the app and use its status colours; greys marked "ours" are steps between Iron and Steel Gray
# --------------------------------------------------------------------------- #
BG = "#000000"                  # Black (CMU)
GRID = "#2E2E2E"                # border token (ours)
TICK = "#8C8C8F"                # text-muted token (ours, Iron Gray lifted)
TEXT = "#E0E0E0"                # Steel Gray (CMU)
GHOST = "#8C8C8F"               # layers k-2..k-5 (drawn at half alpha)
GHOST_BELOW = "#E0E0E0"         # layer k-1 (what layer k must sit on) — Steel Gray, dashed
CAL_BOX = "#6D6E71"             # Iron Gray (CMU)
SLICE_OUTLINE = "#2E2E2E"
SLICE_RAW = "#E0E0E0"           # slice polygons when no columns/paths exist yet (and the progress thumbnail)
DROPPED = "#8C8C8F"             # v0.4.2: what the min-trace filter removed on layer k (not printed) — grey, dashed
DROPPED_LABEL = "not printed (narrower than the min trace)"
STATUS_COLOR = {"ok": "#009647", "warn": "#FDB515", "fail": "#EF3A47"}   # Green / Gold Thread, Scots Rose (CMU Tartan)
PATH_COLOR = {"wall": "#FFFFFF", "outline": "#E0E0E0", "fill": "#A9A9AC", "frame": "#6D6E71"}   # White, Steel, (ours), Iron
PTS_PER_QUARTER = 12

_SEV_RANK = {Severity.INFO: 0, Severity.WARN: 1, Severity.FAIL: 2}
_SEV_STATUS = {Severity.INFO: "ok", Severity.WARN: "warn", Severity.FAIL: "fail"}


# --------------------------------------------------------------------------- #
# bulge → arc sampling
# --------------------------------------------------------------------------- #
def bulge_arc_points(p1: tuple[float, float], p2: tuple[float, float], bulge: float,
                     pts_per_quarter: int = PTS_PER_QUARTER) -> np.ndarray:
    """Sample the AutoCAD bulge segment p1→p2 as an (n, 2) polyline.

    bulge = tan(included_angle / 4); positive = counter-clockwise from p1 to
    p2 (DXF convention).  Both end points are returned exactly.  A zero bulge
    or a degenerate chord yields the two end points.
    """
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    d = math.hypot(dx, dy)
    if d < 1e-12 or abs(bulge) < 1e-9:
        return np.array([[x1, y1], [x2, y2]], dtype=float)
    theta = 4.0 * math.atan(bulge)                      # signed included angle
    r = d / (2.0 * math.sin(abs(theta) / 2.0))
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    nx, ny = -dy / d, dx / d                            # left-hand normal of travel
    t = math.tan(theta / 2.0)
    h = (d / 2.0) / t if abs(t) > 1e-12 else 0.0        # signed offset of centre along n
    cx, cy = mx + h * nx, my + h * ny
    a1 = math.atan2(y1 - cy, x1 - cx)
    n = max(2, int(math.ceil(abs(theta) / (math.pi / 2.0) * pts_per_quarter)) + 1)
    ang = np.linspace(a1, a1 + theta, n)
    xs = cx + r * np.cos(ang)
    ys = cy + r * np.sin(ang)
    xs[0], ys[0], xs[-1], ys[-1] = x1, y1, x2, y2
    return np.column_stack([xs, ys])


def path_polyline(pf: PathFeature, pts_per_quarter: int = PTS_PER_QUARTER) -> np.ndarray:
    """Expand a PathFeature (vertices + bulges, open or closed) into an (n, 2) polyline."""
    verts = pf.vertices
    if len(verts) == 0:
        return np.zeros((0, 2))
    if len(verts) == 1:
        return np.array([verts[0]], dtype=float)
    segs = list(range(len(verts) - 1))
    if pf.closed:
        segs.append(len(verts) - 1)                     # closing segment uses the last bulge
    pieces: list[np.ndarray] = []
    for i in segs:
        j = (i + 1) % len(verts)
        b = pf.bulges[i] if i < len(pf.bulges) else 0.0
        pts = bulge_arc_points(verts[i], verts[j], b, pts_per_quarter)
        pieces.append(pts if not pieces else pts[1:])   # drop duplicated joint
    return np.vstack(pieces)


# --------------------------------------------------------------------------- #
# flag index + bounds
# --------------------------------------------------------------------------- #
def index_flags(plan: BuildPlan, codes: Optional[Iterable[str]] = None
                ) -> dict[str, dict[Optional[int], Severity]]:
    """Map feature id → {k: worst severity} for the given flag codes (None = every code, v0.3: a
    feature named by ANY WARN / FAIL flag is drawn in its status colour — new codes included).

    Ids come from ``Flag.feature_ids`` (pairwise flags: both columns), else
    ``Flag.feature_id``, else — v0.1 CLEARANCE flags only — the ``"A–B: ..."``
    message prefix.  ``k is None`` means the flag applies to the whole feature.
    Mesh-level flags (e.g. OVERHANG) name no column and colour nothing.
    """
    codes = None if codes is None else set(codes)
    out: dict[str, dict[Optional[int], Severity]] = {}

    def _put(fid: str, k: Optional[int], sev: Severity) -> None:
        d = out.setdefault(fid, {})
        if k not in d or _SEV_RANK[sev] > _SEV_RANK[d[k]]:
            d[k] = sev

    for f in plan.flags:
        if codes is not None and f.code not in codes:
            continue
        ids: list[str] = [i for i in (getattr(f, "feature_ids", ()) or ()) if i]
        if ids:
            pass
        elif f.feature_id:
            ids = [f.feature_id]
        elif f.code == "CLEARANCE" and ":" in f.message:     # v0.1 CLEARANCE flags carried no ids
            head = f.message.split(":", 1)[0]
            sep = "–" if "–" in head else "-"
            ids = [s.strip() for s in head.split(sep) if s.strip()]
        for fid in ids:
            _put(fid, f.k, f.severity)
    # Per-column summary flags (rules.check_columns: "ANGLE" in c.flags) are a whole-column FAIL only for
    # a plan WITHOUT per-step ANGLE flags for that column (v0.1 plans). When the steps carry their own
    # flags, the summary would paint the column red on its printable layers too (blind v0.3, 3.5).
    if codes is None or "ANGLE" in codes:
        angle_k = {i for f in plan.flags if f.code == "ANGLE" and f.k is not None
                   for i in ([*(getattr(f, "feature_ids", ()) or ())] or [f.feature_id]) if i}
        for c in plan.columns:
            if "ANGLE" in c.flags and c.id not in angle_k:
                _put(c.id, None, Severity.FAIL)
    return out


def column_status(col: Column, k: Optional[int], flag_index: dict[str, dict[Optional[int], Severity]],
                  critical_deg: Optional[float] = None) -> str:
    """'ok' | 'warn' | 'fail' for a column at layer k (k=None → whole column)."""
    d = flag_index.get(col.id)
    worst = Severity.INFO
    if d:
        if k is None:
            worst = max(d.values(), key=lambda s: _SEV_RANK[s])
        else:
            for kk in (k, None):
                if kk in d and _SEV_RANK[d[kk]] > _SEV_RANK[worst]:
                    worst = d[kk]
    if k is None and critical_deg is not None and col.min_lean_deg < critical_deg - ANGLE_EPS_DEG:
        worst = Severity.FAIL
    return _SEV_STATUS[worst]


def path_status(pf: PathFeature, flag_index: dict[str, dict[Optional[int], Severity]]) -> str:
    """'ok' | 'warn' | 'fail' for a path feature from flags naming its id (at its own layer or whole-feature)."""
    d = flag_index.get(pf.id) if pf.id else None
    worst = Severity.INFO
    if d:
        for kk in (pf.k, None):
            if kk in d and _SEV_RANK[d[kk]] > _SEV_RANK[worst]:
                worst = d[kk]
    return _SEV_STATUS[worst]


def plan_bounds(plan: BuildPlan, margin_frac: float = 0.0) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) in mm of all geometry (columns incl. radius,
    expanded path arcs, slice polygons, and — v0.4.2 — the polygons the min-trace
    filter dropped, so a plan where everything was dropped still frames the part).
    The calibration box is NOT included so micro-structures are not dwarfed by
    the 10 mm square."""
    xs: list[float] = []
    ys: list[float] = []
    for c in plan.columns:
        arr = np.asarray([(x, y) for (_, x, y) in c.centers], dtype=float)
        if arr.size:
            xs += [arr[:, 0].min() - c.max_radius_mm, arr[:, 0].max() + c.max_radius_mm]     # (v1.6 work-package: widest)
            ys += [arr[:, 1].min() - c.max_radius_mm, arr[:, 1].max() + c.max_radius_mm]
    for pf in plan.paths:
        pts = path_polyline(pf)
        if pts.size:
            xs += [pts[:, 0].min(), pts[:, 0].max()]
            ys += [pts[:, 1].min(), pts[:, 1].max()]
    for L in plan.layers:
        for poly in [*(getattr(L, "polygons", []) or []), *(getattr(L, "dropped_polygons", None) or [])]:
            b = getattr(poly, "bounds", None)
            if b and len(b) == 4 and all(math.isfinite(v) for v in b):
                xs += [b[0], b[2]]
                ys += [b[1], b[3]]
    if not xs:
        half = (plan.cal_box_mm / 2.0) if plan.cal_box_mm else 1.0
        xs, ys = [-half, half], [-half, half]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    span = max(xmax - xmin, ymax - ymin, 1e-3)
    m = span * margin_frac
    # square the window so aspect='equal' fills the canvas
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    half = span / 2.0 + m
    return (cx - half, cx + half, cy - half, cy + half)


def _tight(fig: Figure, pad: float) -> None:
    """tight_layout without the 'cannot be made large enough' chatter on tiny thumbnails."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(pad=pad)


def _sheet_font(size: int):
    """A TrueType font that can draw 'µ' and '°' (matplotlib ships DejaVu Sans);
    falls back to Pillow's bitmap font."""
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# save report
# --------------------------------------------------------------------------- #
@dataclass
class SaveReport:
    """What :meth:`LayerSweep.save` wrote."""
    files: list[Path] = field(default_factory=list)
    format: str = "png"
    note: str = ""

    @property
    def n_files(self) -> int:
        return len(self.files)


# --------------------------------------------------------------------------- #
# the sweep
# --------------------------------------------------------------------------- #
class LayerSweep:
    """Render layer-by-layer frames of a BuildPlan, in memory.

    Parameters
    ----------
    plan : BuildPlan
    size_px : (w, h) of each frame in pixels
    dpi : figure dpi (size_px / dpi = inches)
    show_prior : draw a fading grey ghost of layers k-1 … k-n_prior (k-1 dashed and brighter)
    n_prior : number of ghost layers
    show_slice : outline the raw slice polygons of layer k (if plan.layers)
    layer_status : optional ``progress.LayerStatus`` list of the FULL slice (``SliceResult.layer_status()``);
        its severity and codes go into the frame title.  Without it the title uses the flags of layer k.
    max_labels : most code labels drawn per frame (every flagged spot still gets its × marker)
    """

    def __init__(self, plan: BuildPlan, *, size_px: tuple[int, int] = (900, 900), dpi: int = 100,
                 show_prior: bool = True, n_prior: int = 5, show_slice: bool = True,
                 margin_frac: float = 0.06, layer_status: Optional[Sequence] = None,
                 max_labels: int = 14) -> None:
        self.plan = plan
        self.size_px = (int(size_px[0]), int(size_px[1]))
        self.dpi = int(dpi)
        self.show_prior = show_prior
        self.n_prior = int(n_prior)
        self.show_slice = show_slice
        self.max_labels = int(max_labels)
        self.bounds = plan_bounds(plan, margin_frac)
        self.n_layers = plan.n_layers
        self._flags = index_flags(plan)
        self._status = {int(getattr(s, "k")): s for s in (layer_status or ()) if getattr(s, "k", None) is not None}
        self._flags_by_k: dict[int, list] = {}
        for f in plan.flags:
            if f.k is not None and f.severity in (Severity.WARN, Severity.FAIL):
                self._flags_by_k.setdefault(int(f.k), []).append(f)
        self._paths_by_id: dict[str, PathFeature] = {pf.id: pf for pf in plan.paths if pf.id}
        self._cols_by_id: dict[str, Column] = {c.id: c for c in plan.columns}
        self._cols_by_k: dict[int, list[tuple[Column, float, float]]] = {}
        for c in plan.columns:
            for (k, x, y) in c.centers:
                self._cols_by_k.setdefault(k, []).append((c, x, y))
        self._paths_by_k: dict[int, list[PathFeature]] = {}
        for pf in plan.paths:
            self._paths_by_k.setdefault(pf.k, []).append(pf)
        self._poly_cache: dict[int, np.ndarray] = {}
        n = max(self.n_layers, 1)
        per_k = np.zeros(n, dtype=int)
        for k, items in self._cols_by_k.items():
            if 0 <= k < n:      # v0.7: printed drops (growth matching: extra drops count, left-out drops don't)
                per_k[k] += sum(max(0, 1 + int(c.extra_drops.get(k, 0))) for (c, _, _) in items)
        for k, items in self._paths_by_k.items():
            if 0 <= k < n:
                per_k[k] += len(items)
        self._feat_cum = np.cumsum(per_k) * max(1, plan.passes)
        self._feat_total = int(self._feat_cum[-1]) if self.n_layers else 0

    # ----------------------------------------------------------------- utils
    def z_um(self, k: int) -> float:
        """Nominal z of layer k in µm (slice z if known, else k × layer height)."""
        if k < len(self.plan.layers):
            return float(self.plan.layers[k].z_mm) * 1000.0
        return k * self.plan.profile.layer_height_um

    def _polyline(self, pf: PathFeature) -> np.ndarray:
        key = id(pf)
        pts = self._poly_cache.get(key)
        if pts is None:
            pts = path_polyline(pf)
            self._poly_cache[key] = pts
        return pts

    def _check_k(self, k: int) -> None:
        if self.n_layers == 0:
            raise ValueError("plan has no layers, columns or paths to draw")
        if not (0 <= k < self.n_layers):
            raise IndexError(f"k={k} outside 0..{self.n_layers - 1}")

    # --------------------------------------------------------------- drawing
    def _style_axes(self, ax, compact: bool) -> None:
        ax.set_facecolor(BG)
        ax.set_aspect("equal", adjustable="box")
        xmin, xmax, ymin, ymax = self.bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=TICK, labelsize=6 if compact else 8, length=3)
        if compact:
            ax.set_xticklabels([])
            ax.set_yticklabels([])
        else:
            ax.set_xlabel("x (mm)", color=TICK, fontsize=9)
            ax.set_ylabel("y (mm)", color=TICK, fontsize=9)

    def _draw_layer(self, ax, k: int, *, ghost_alpha: Optional[float] = None, lw: float = 1.2,
                    ghost_color: str = GHOST, ls="-") -> None:
        """Draw columns + paths of layer k; ghost_alpha → single grey style (`ghost_color`, `ls`)."""
        items = self._cols_by_k.get(k, [])
        if items:
            offsets = np.array([(x, y) for (_, x, y) in items])
            diam = np.array([2.0 * c.radius_at(k) for (c, _, _) in items])        # v1.6 (work-package): per layer
            if ghost_alpha is None:
                colors = [STATUS_COLOR[column_status(c, k, self._flags)] for (c, _, _) in items]
                alpha = 1.0
            else:
                colors, alpha = [ghost_color] * len(items), ghost_alpha
            ec = EllipseCollection(diam, diam, np.zeros(len(items)), units="xy", offsets=offsets,
                                   offset_transform=ax.transData, facecolors="none",
                                   edgecolors=colors, linewidths=lw, alpha=alpha, linestyles=ls)
            ax.add_collection(ec)
            if ghost_alpha is None:
                ax.scatter(offsets[:, 0], offsets[:, 1], s=6, c=colors, marker=".", linewidths=0, zorder=4)
        for pf in self._paths_by_k.get(k, []):
            pts = self._polyline(pf)
            if pts.shape[0] < 2:
                continue
            if ghost_alpha is not None:
                color = ghost_color
            else:
                color = PATH_COLOR.get(pf.kind, TEXT)
                if pf.id:
                    st = path_status(pf, self._flags)
                    if st != "ok":
                        color = STATUS_COLOR[st]
            ax.add_collection(LineCollection([pts], colors=[color], linewidths=lw * (1.6 if (
                ghost_alpha is None and color in (STATUS_COLOR["warn"], STATUS_COLOR["fail"])) else 1.0),
                alpha=ghost_alpha if ghost_alpha is not None else 1.0, linestyles=ls, zorder=3))

    def dropped_polygons(self, k: int) -> list:
        """The polygons the min-trace filter removed on layer k (``SliceLayer.dropped_polygons``, v0.4.2)."""
        if not 0 <= k < len(self.plan.layers):
            return []
        return [p for p in (getattr(self.plan.layers[k], "dropped_polygons", None) or [])
                if getattr(p, "exterior", None) is not None and not p.is_empty]

    def _draw_dropped(self, ax, k: int, compact: bool) -> int:
        """Grey dashed outlines (faint grey fill) of what was dropped on layer k; returns how many."""
        from matplotlib.collections import PathCollection
        polys = self.dropped_polygons(k)
        paths = [p for p in (_polygon_path(poly) for poly in polys) if p is not None]
        if not paths:
            return 0
        ax.add_collection(PathCollection(paths, facecolors=DROPPED, alpha=0.10, linewidths=0, zorder=1.5))
        ax.add_collection(PathCollection(paths, facecolors="none", edgecolors=DROPPED,
                                         linewidths=0.8 if compact else 1.1, linestyles=(0, (4, 2.5)), zorder=2.5))
        return len(paths)

    def _feature_xy(self, f, k: int) -> Optional[tuple[float, float]]:
        """Where a flag of layer k is drawn: its xy, else the column / path it names.  A DROPPED flag (v0.4.2) is
        drawn ON the largest dropped polygon of the layer (its xy is a centroid — the empty middle of a ring)."""
        if f.code == "DROPPED":
            gone = self.dropped_polygons(k)
            if gone:
                rp = max(gone, key=lambda p: p.area).representative_point()
                return float(rp.x), float(rp.y)
        if f.xy_mm is not None:
            return float(f.xy_mm[0]), float(f.xy_mm[1])
        for fid in [*(getattr(f, "feature_ids", ()) or ()), f.feature_id]:
            if not fid:
                continue
            c = self._cols_by_id.get(fid)
            if c is not None:
                xy = c.center_at(k) or (c.centers[0][1], c.centers[0][2])
                return float(xy[0]), float(xy[1])
            pf = self._paths_by_id.get(fid)
            if pf is not None and pf.vertices:
                return float(pf.vertices[0][0]), float(pf.vertices[0][1])
        return None

    def layer_verdict(self, k: int) -> tuple[str, tuple[str, ...]]:
        """(severity, codes) of layer k — from layer_status when given (FULL slice), else its flags."""
        s = self._status.get(int(k))
        if s is not None:
            return str(getattr(s.severity, "value", s.severity)), tuple(s.codes)
        flags = self._flags_by_k.get(int(k), [])
        if not flags:
            return "ok", ()
        sev = "fail" if any(f.severity == Severity.FAIL for f in flags) else "warn"
        return sev, tuple(dict.fromkeys(f.code for f in flags))

    def _draw_flag_marks(self, ax, k: int, compact: bool) -> int:
        """× marker + code label for every WARN / FAIL flag of layer k (labels capped at max_labels).
        Returns the number of flagged spots."""
        spots: dict[tuple[float, float], dict] = {}
        for f in sorted(self._flags_by_k.get(k, []), key=lambda f: 0 if f.severity == Severity.FAIL else 1):
            xy = self._feature_xy(f, k)
            if xy is None:
                continue
            key = (round(xy[0], 4), round(xy[1], 4))
            s = spots.setdefault(key, dict(xy=xy, codes=[], fail=False))
            if f.code not in s["codes"]:
                s["codes"].append(f.code)
            s["fail"] = s["fail"] or f.severity == Severity.FAIL
        if not spots:
            return 0
        pts = list(spots.values())
        xs = [p["xy"][0] for p in pts]
        ys = [p["xy"][1] for p in pts]
        cols = [STATUS_COLOR["fail" if p["fail"] else "warn"] for p in pts]
        ax.scatter(xs, ys, marker="x", s=22 if compact else 46, c=cols, linewidths=1.0 if compact else 1.5,
                   zorder=6)
        if not compact:
            # one label per cluster: a spot within 6 % of the view of an already labelled spot with the
            # same codes gets its × only (the labels would sit on top of each other)
            near = 0.06 * (self.bounds[1] - self.bounds[0])
            done: list[tuple[float, float, str]] = []
            for p, c in zip(pts, cols):
                if len(done) >= self.max_labels:
                    break
                txt = ", ".join(p["codes"])
                x, y = p["xy"]
                if any(t == txt and math.hypot(x - dx, y - dy) < near for dx, dy, t in done):
                    continue
                done.append((x, y, txt))
                ax.annotate(txt, p["xy"], xytext=(7, 6), textcoords="offset points", color=c,
                            fontsize=7.5, fontweight="bold", zorder=7, clip_on=True,
                            bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec=c, lw=0.6, alpha=0.85))
        return len(pts)

    def _draw(self, fig: Figure, k: int, compact: bool = False) -> None:
        plan = self.plan
        fig.set_facecolor(BG)
        ax = fig.add_subplot(111)
        self._style_axes(ax, compact)
        # calibration square (clipped by the axes if the structure is small)
        if plan.cal_box_mm:
            h = plan.cal_box_mm / 2.0
            ax.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fill=False, edgecolor=CAL_BOX,
                                   linewidth=0.9, linestyle=(0, (4, 3)), zorder=1))
        # raw slice polygons of this layer
        if self.show_slice and k < len(plan.layers):
            # unclassified plans (no columns/paths) show the raw slice as the main content
            raw_only = not self._cols_by_k and not self._paths_by_k
            col, lw, ls = (SLICE_RAW, 1.1, "-") if raw_only else (SLICE_OUTLINE, 0.7, ":")
            for poly in getattr(plan.layers[k], "polygons", []) or []:
                ext = getattr(poly, "exterior", None)
                if ext is None:
                    continue
                xy = np.asarray(ext.coords)
                ax.plot(xy[:, 0], xy[:, 1], color=col, linewidth=lw, linestyle=ls, zorder=2)
                for ring in getattr(poly, "interiors", []):
                    xy = np.asarray(ring.coords)
                    ax.plot(xy[:, 0], xy[:, 1], color=col, linewidth=lw, linestyle=ls, zorder=2)
        # v0.4.2: what the min-trace filter dropped on this layer — grey, dashed, faintly filled: NOT printed
        n_dropped = self._draw_dropped(ax, k, compact) if self.show_slice else 0
        # ghosts: k-n_prior … k-2 faint grey; k-1 (what layer k sits on) dashed and brighter
        if self.show_prior and self.n_prior > 0:
            for age in range(self.n_prior, 0, -1):
                kk = k - age
                if kk < 0:
                    continue
                if age == 1:
                    self._draw_layer(ax, kk, ghost_alpha=0.75, lw=0.9, ghost_color=GHOST_BELOW, ls=(0, (3, 2)))
                else:
                    self._draw_layer(ax, kk, ghost_alpha=0.30 * (1.0 - age / (self.n_prior + 1.0)), lw=0.8)
        # current layer, then the flag marks on top
        self._draw_layer(ax, k)
        n_spots = self._draw_flag_marks(ax, k, compact)
        # title / HUD / legend
        n_cols = len(self._cols_by_k.get(k, []))
        n_paths = len(self._paths_by_k.get(k, []))
        # compact (contact-sheet tiles): the plan name is in the sheet's header, and the status sits INSIDE the tile's
        # top-right corner on a backing box — beside the title it overprinted it (v0.8 fix round, blind QA #28)
        title = f"k={k}   z={self.z_um(k):.1f} µm" if compact else f"{plan.name}    k={k}    z={self.z_um(k):.1f} µm"
        ax.set_title(title, color=TEXT, fontsize=8 if compact else 11, loc="left", pad=6)
        sev, codes = self.layer_verdict(k)
        if sev in ("warn", "fail"):
            label = f"{sev.upper()}: {', '.join(codes)}" if codes else sev.upper()
            if compact:
                ax.text(0.99, 0.985, label, transform=ax.transAxes, color=STATUS_COLOR[sev], fontsize=7,
                        fontweight="bold", ha="right", va="top", zorder=9,
                        bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.85))
            else:
                ax.text(1.0, 1.0, label, transform=ax.transAxes, color=STATUS_COLOR[sev], fontsize=10,
                        fontweight="bold", ha="right", va="bottom")
        if n_dropped and not n_cols and not n_paths:
            # nothing is printed on this layer: say so in the middle of the frame (an empty frame reads as a bug)
            ax.text(0.5, 0.5, "not printed" if compact else (
                        f"nothing printed on this layer\neverything is narrower than the "
                        f"{plan.profile.min_trace_um:g} µm min trace"),
                    transform=ax.transAxes, color=TEXT, fontsize=7 if compact else 12, ha="center", va="center",
                    zorder=8, bbox=dict(boxstyle="round,pad=0.4", fc=BG, ec=DROPPED, lw=0.8, alpha=0.9))
        if not compact:
            done = int(self._feat_cum[k]) if self.n_layers else 0
            hud = (f"layer {k + 1}/{self.n_layers}  |  arcs {n_cols}  paths {n_paths}  |  "
                   f"features ≤k: {done} / {self._feat_total}")
            if n_dropped:
                hud += f"  |  not printed: {n_dropped} contour(s)"
            if n_spots:
                hud += f"  |  flagged spots {n_spots} (×; one code label per cluster)"
            if plan.cal_box_mm:
                xmin, xmax, _, _ = self.bounds
                if (xmax - xmin) < plan.cal_box_mm:
                    hud += f"  |  cal box {plan.cal_box_mm:.0f} mm outside view"
            ax.text(0.01, 0.01, hud, transform=ax.transAxes, color=TICK, fontsize=8, ha="left", va="bottom")
            self._legend(ax, k)

    def _legend(self, ax, k: int) -> None:
        # v0.4.2: only what this plan can draw (a plan without pillars lists no arc entries)
        handles = []
        if self.plan.columns:
            handles += [
                Line2D([], [], marker="o", color=STATUS_COLOR["ok"], markerfacecolor="none", linestyle="",
                       label="arc ok"),
                Line2D([], [], marker="o", color=STATUS_COLOR["warn"], markerfacecolor="none", linestyle="",
                       label="arc WARN (e.g. overlap / clearance / converge)"),
                Line2D([], [], marker="o", color=STATUS_COLOR["fail"], markerfacecolor="none", linestyle="",
                       label="arc FAIL (e.g. < critical angle, SUPPORT)"),
            ]
        if any(path_status(pf, self._flags) != "ok" for pf in self.plan.paths if pf.id):
            handles.append(Line2D([], [], color=STATUS_COLOR["fail"], label="path flagged (e.g. SUPPORT)"))
        if self._flags_by_k.get(k):
            handles.append(Line2D([], [], marker="x", color=STATUS_COLOR["fail"], linestyle="",
                                  label="flag on this layer (code)"))
        kinds = {pf.kind for pf in self.plan.paths}
        for kind in ("wall", "outline", "fill", "frame"):
            if kind in kinds:
                handles.append(Line2D([], [], color=PATH_COLOR[kind], label=f"{kind} polyline"))
        if self.show_prior and (self._cols_by_k or self._paths_by_k):
            handles.append(Line2D([], [], color=GHOST_BELOW, linestyle=(0, (3, 2)), label="layer k-1 (below)"))
            if self.n_prior > 1:
                handles.append(Line2D([], [], color=GHOST, alpha=0.5, label=f"layers k-2..k-{self.n_prior}"))
        if self.plan.cal_box_mm:
            handles.append(Line2D([], [], color=CAL_BOX, linestyle="--", label=f"cal box {self.plan.cal_box_mm:.0f} mm"))
        if self.show_slice and self.plan.layers:
            if self._cols_by_k or self._paths_by_k:
                handles.append(Line2D([], [], color=SLICE_OUTLINE, linestyle=":", label="slice polygon"))
            elif any(L.polygons for L in self.plan.layers):
                handles.append(Line2D([], [], color=SLICE_RAW, label="slice polygon (unclassified)"))
            if self.dropped_polygons(k):
                handles.append(Line2D([], [], color=DROPPED, linestyle=(0, (4, 2.5)), label=DROPPED_LABEL))
        if not handles:
            return
        leg = ax.legend(handles=handles, loc="best", fontsize=7, facecolor=BG, edgecolor=GRID,
                        labelcolor=TEXT, framealpha=0.85)         # 'best' = least overlap with geometry
        leg.set_zorder(10)

    def _render(self, k: int, size_px: tuple[int, int], compact: bool) -> bytes:
        fig = Figure(figsize=(size_px[0] / self.dpi, size_px[1] / self.dpi), dpi=self.dpi, facecolor=BG)
        FigureCanvasAgg(fig)
        self._draw(fig, k, compact=compact)
        _tight(fig, 0.6 if compact else 1.0)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self.dpi, facecolor=BG)
        return buf.getvalue()

    # ------------------------------------------------------------ public API
    def frame(self, k: int) -> bytes:
        """PNG bytes of layer k (never written to disk)."""
        self._check_k(k)
        return self._render(k, self.size_px, compact=False)

    def frames(self, step: int = 1) -> Iterator[bytes]:
        """Generator of PNG bytes for k = 0, step, 2·step, …"""
        step = max(1, int(step))
        for k in range(0, self.n_layers, step):
            yield self.frame(k)

    def sheet_layers(self, n: int = 12) -> list[int]:
        """Evenly spaced layer indices used by :meth:`contact_sheet`."""
        if self.n_layers == 0:
            return []
        n = max(1, min(int(n), self.n_layers))
        return sorted({int(round(v)) for v in np.linspace(0, self.n_layers - 1, n)})

    def contact_sheet(self, n: int = 12, thumb_px: int = 300, cols: int = 4) -> bytes:
        """PNG grid of n evenly spaced layers with a one-line header."""
        from PIL import Image, ImageDraw
        ks = self.sheet_layers(n)
        if not ks:
            raise ValueError("plan has nothing to draw")
        cols = max(1, min(cols, len(ks)))
        rows = int(math.ceil(len(ks) / cols))
        header = 34
        sheet = Image.new("RGB", (cols * thumb_px, rows * thumb_px + header), BG)
        for i, k in enumerate(ks):
            png = self._render(k, (thumb_px, thumb_px), compact=True)
            im = Image.open(io.BytesIO(png)).convert("RGB")
            sheet.paste(im, ((i % cols) * thumb_px, header + (i // cols) * thumb_px))
        d = ImageDraw.Draw(sheet)
        p = self.plan
        txt = (f"{p.name}  |  {self.n_layers} layers  {len(p.columns)} columns  {len(p.paths)} paths  "
               f"|  {p.predicted_features()} predicted features  |  worst: {p.worst_flag().value.upper()}  "
               f"|  layer {p.profile.layer_height_um:g} µm  droplet {p.profile.droplet_um:g} µm  "
               f"crit {p.profile.critical_angle_deg:g}°")
        d.text((8, 9), txt, fill=TEXT, font=_sheet_font(14))
        out = io.BytesIO()
        sheet.save(out, format="PNG")
        return out.getvalue()

    def save(self, folder: Path | str, fmt: str = "png", step: int = 1, fps: int = 12,
             stem: Optional[str] = None) -> SaveReport:
        """Write the sweep to ``folder`` — the ONLY method of this class that writes files.

        fmt="png": one ``<stem>_kNNNN.png`` per layer (every ``step``).
        fmt="mp4": H.264 movie via matplotlib's FFMpegWriter; if ffmpeg is not on
        PATH the sweep is written as an animated GIF with Pillow instead and the
        returned ``SaveReport.note`` says so.
        """
        if self.n_layers == 0:
            raise ValueError("plan has nothing to draw")
        folder = Path(folder).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        stem = stem or self.plan.name
        step = max(1, int(step))
        ks = list(range(0, self.n_layers, step))
        fmt = fmt.lower()
        if fmt == "png":
            files = []
            for k in ks:
                pth = folder / f"{stem}_k{k:04d}.png"
                pth.write_bytes(self.frame(k))
                files.append(pth)
            return SaveReport(files, "png", f"{len(files)} PNG frames (step {step})")
        if fmt not in ("mp4", "gif"):
            raise ValueError("fmt must be 'png' or 'mp4'")
        if fmt == "mp4" and shutil.which("ffmpeg"):
            try:
                return self._save_mp4(folder / f"{stem}_sweep.mp4", ks, fps)
            except Exception as exc:  # pragma: no cover - depends on the local ffmpeg build
                note = f"FFMpegWriter failed ({exc.__class__.__name__}: {exc}); wrote an animated GIF instead."
                return self._save_gif(folder / f"{stem}_sweep.gif", ks, fps, note)
        note = ("ffmpeg not found on PATH — wrote an animated GIF instead of MP4."
                if fmt == "mp4" else f"animated GIF, {len(ks)} frames")
        return self._save_gif(folder / f"{stem}_sweep.gif", ks, fps, note)

    def _save_mp4(self, path: Path, ks: list[int], fps: int) -> SaveReport:
        from matplotlib.animation import FFMpegWriter
        w = self.size_px[0] + (self.size_px[0] % 2)      # yuv420p needs even dimensions
        h = self.size_px[1] + (self.size_px[1] % 2)
        fig = Figure(figsize=(w / self.dpi, h / self.dpi), dpi=self.dpi, facecolor=BG)
        FigureCanvasAgg(fig)
        writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        with writer.saving(fig, str(path), dpi=self.dpi):
            for k in ks:
                fig.clf()
                self._draw(fig, k)
                _tight(fig, 1.0)
                writer.grab_frame(facecolor=BG)
        return SaveReport([path], "mp4", f"MP4, {len(ks)} frames @ {fps} fps")

    def _save_gif(self, path: Path, ks: list[int], fps: int, note: str) -> SaveReport:
        from PIL import Image
        imgs = [Image.open(io.BytesIO(self.frame(k))).convert("P", palette=Image.ADAPTIVE) for k in ks]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / max(1, fps)), loop=0)
        return SaveReport([path], "gif", note)


# --------------------------------------------------------------------------- #
# v0.3: layer-status strip and the live-slice thumbnail (both in memory, PNG bytes)
# --------------------------------------------------------------------------- #
STRIP_COLOR = {-1: "#2E2E2E", 0: STATUS_COLOR["ok"], 1: STATUS_COLOR["warn"], 2: STATUS_COLOR["fail"]}
_STATUS_RANK = {"ok": 0, "info": 0, "warn": 1, "fail": 2}


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def status_ranks(statuses: Sequence, n_layers: Optional[int] = None) -> np.ndarray:
    """Per-layer rank (−1 = no status reported, 0 = ok / info, 1 = warn, 2 = fail) from
    ``progress.LayerStatus`` objects (``.k``, ``.severity``), dicts with those keys, or plain
    severity strings (index = k)."""
    items = list(statuses or ())
    n = int(n_layers) if n_layers is not None else 0
    ks: list[int] = []
    rs: list[int] = []
    for i, s in enumerate(items):
        if isinstance(s, str):
            k, sev = i, s
        elif isinstance(s, dict):
            k, sev = s.get("k", i), s.get("severity", "ok")
        else:
            k, sev = getattr(s, "k", i), getattr(s, "severity", "ok")
        sev = getattr(sev, "value", sev)
        ks.append(int(k))
        rs.append(_STATUS_RANK.get(str(sev).lower(), 0))
    if ks:
        n = max(n, max(ks) + 1)
    ranks = np.full(max(n, 0), -1, dtype=np.int8)
    for k, r in zip(ks, rs):
        if 0 <= k < n and r > ranks[k]:
            ranks[k] = r
    return ranks


def strip_bins(ranks: np.ndarray, n_bins: int) -> np.ndarray:
    """Worst rank per bin: one bin per layer when there are at most `n_bins` layers, else layers
    [⌊i·N/n⌋, ⌊(i+1)·N/n⌋) per bin — a single failing layer is never binned away."""
    ranks = np.asarray(ranks)
    n = len(ranks)
    if n == 0:
        return ranks.copy()
    nb = max(1, min(int(n_bins), n))
    starts = (np.arange(nb, dtype=np.int64) * n) // nb
    return np.maximum.reduceat(ranks, starts)


def status_strip_png(statuses: Sequence, n_layers: Optional[int] = None, *, width_px: int = 900,
                     bar_px: int = 22, marker_k: Optional[int] = None, ticks: int = 5) -> bytes:
    """PNG of the layer-status strip: one cell per layer (binned to `width_px` when there are more
    layers than pixels; each bin shows its WORST layer), green ok / amber warn / red fail, grey where no
    status was reported; a white mark at `marker_k` (the layer on screen) and k labels underneath."""
    from PIL import Image, ImageDraw
    ranks = status_ranks(statuses, n_layers)
    n = len(ranks)
    width_px = int(width_px)
    lab_h = 16
    img = Image.new("RGB", (width_px, bar_px + lab_h + 6), BG)
    if n:
        bins = strip_bins(ranks, width_px)
        row = np.array([_hex_rgb(STRIP_COLOR[int(r)]) for r in bins], dtype=np.uint8)[None, :, :]
        bar = Image.fromarray(np.repeat(row, bar_px, axis=0), "RGB").resize((width_px, bar_px), Image.NEAREST)
        img.paste(bar, (0, 2))
    d = ImageDraw.Draw(img)
    font = _sheet_font(11)
    if n:
        for t in range(ticks):
            k = int(round(t * (n - 1) / max(1, ticks - 1)))
            x = int((k + 0.5) / n * width_px)
            d.line([(x, bar_px + 2), (x, bar_px + 5)], fill=TICK)
            lab = f"k {k:,}"
            w = d.textlength(lab, font=font) if hasattr(d, "textlength") else 6 * len(lab)
            d.text((min(max(0, x - w / 2), width_px - w), bar_px + 6), lab, fill=TICK, font=font)
    if marker_k is not None and n and 0 <= int(marker_k) < n:
        x = int((int(marker_k) + 0.5) / n * width_px)
        d.rectangle([max(0, x - 1), 0, min(width_px - 1, x + 1), bar_px + 3], fill="#ffffff")
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _polygon_path(poly):
    """matplotlib Path of a shapely Polygon with its holes (even-odd fill)."""
    from matplotlib.path import Path as MPath
    verts, codes = [], []
    for ring in [poly.exterior, *getattr(poly, "interiors", [])]:
        xy = np.asarray(ring.coords, dtype=float)
        if len(xy) < 3:
            continue
        verts += xy.tolist()
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return MPath(verts, codes) if verts else None


def polygons_png(polygons: Sequence, *, size_px: int = 300, bounds: Optional[tuple] = None,
                 title: str = "", dpi: int = 100) -> bytes:
    """Thumbnail (PNG bytes, in memory) of slice polygons in mm — the layer the pipeline sliced last
    (``ProgressEvent.preview``).  `bounds` = (xmin, xmax, ymin, ymax) keeps the window fixed while the
    slice runs; default = the polygons' own bounding square."""
    from matplotlib.patches import PathPatch
    polys = [p for p in (polygons or []) if getattr(p, "exterior", None) is not None]
    fig = Figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi, facecolor=BG)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG)
    ax.set_aspect("equal", adjustable="box")
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=TICK, labelsize=6, length=2)
    if bounds is None and polys:
        b = np.array([p.bounds for p in polys], dtype=float)
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        span = max(x1 - x0, y1 - y0, 1e-6) * 1.08
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bounds = (cx - span / 2, cx + span / 2, cy - span / 2, cy + span / 2)
    if bounds is not None:
        ax.set_xlim(bounds[0], bounds[1])
        ax.set_ylim(bounds[2], bounds[3])
    for p in polys:
        path = _polygon_path(p)
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor=SLICE_RAW, edgecolor=SLICE_RAW, alpha=0.55, linewidth=0.8))
    if not polys:
        ax.text(0.5, 0.5, "empty layer", transform=ax.transAxes, color=TICK, ha="center", va="center",
                fontsize=8)
    if title:
        ax.set_title(title, color=TEXT, fontsize=8, loc="left", pad=4)
    _tight(fig, 0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=BG)
    return buf.getvalue()


__all__ = ["LayerSweep", "SaveReport", "plan_bounds", "bulge_arc_points", "path_polyline",
           "index_flags", "column_status", "path_status", "STATUS_COLOR", "PATH_COLOR", "BG",
           "status_ranks", "strip_bins", "status_strip_png", "polygons_png"]
