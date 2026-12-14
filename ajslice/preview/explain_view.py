"""
ajslice.preview.explain_view — the picture behind "why does layer k fail?" (v0.4, module).

Draws a :class:`ajslice.explain.LayerExplain` (the v0.4 contract, filled by ``SliceResult.explain_layer(k)``)
in memory (matplotlib Agg → PNG bytes, nothing written):

* layer k−1's cross-section (``below``) filled grey, and the reach limit = ``below`` grown by the allowed step
  (layer height / tan(critical)) as a dashed green line;
* layer k's cross-section (``section``) as a blue outline;
* every flagged overhang spot (``spots[i].polygon``; module keeps only the flagged ones, facet-sized slivers
  are dropped by the size rule) filled red, ringed (so a facet-sized sliver is still seen at the
  scale of the whole layer) and numbered 1, 2, … in the order explain_layer lists them (module: worst first,
  the spot its text describes is spot 1) — the same numbers as :func:`spot_rows` and the 3D view's markers;
  a spot with nothing below it at all carries an infinite protrusion: shown as "nothing below", never as a number;
* every WARN / FAIL flag of the layer that has an xy as an × with its code;
* with spots, a second panel zoomed on spot 1, where the step itself is visible.

When the explanation has no geometry (a parametric plan has no cross-sections), the deposits of layers k−1
(grey, dashed) and k (blue) are drawn instead, if given.  The image is never square (the app's layer
frame is; tools that look for that frame by its shape keep finding it).  Units: geometry in mm (the plan),
axes in µm.
"""
from __future__ import annotations

import io
import math
from typing import Any, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch

from .frames import BG, GRID, STATUS_COLOR, TEXT, TICK, _polygon_path

# palette — v0.5.0 (parent): the CMU tokens of ajslice/ui/theme.py, like frames.py (constants only)
BELOW_FILL = "#6D6E71"          # layer k-1: Iron Gray (CMU)
BELOW_EDGE = "#8C8C8F"          # text-muted token (ours)
SECTION_EDGE = "#FFFFFF"        # layer k's outline: White (layer-current token)
REACH_EDGE = STATUS_COLOR["ok"]  # the reach limit (dashed): Green Thread
SPOT_FILL = STATUS_COLOR["fail"]
MAX_LABELS = 15


def ordered_spots(ex: Any) -> list:
    """The explanation's spots in the order explain_layer gives them (numbers 1, 2, … everywhere in the app)."""
    return list(getattr(ex, "spots", None) or [])


def _num(v: Any, nd: int) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return (round(f, nd) + 0.0) if math.isfinite(f) else None    # + 0.0: no "-0.0" in tables (blind QA #27)


def fmt_um(v: Any, nd: int = 2) -> str:
    """'3.40 µm', or 'nothing below' for an infinite protrusion (no material within reach on layer k−1)."""
    f = _num(v, nd)
    return "nothing below" if f is None else f"{f:.{nd}f} µm"


def spot_rows(ex: Any) -> list[dict]:
    """One display row per spot (µm, °), numbered as in the picture; non-finite values → None + a note."""
    rows = []
    for i, s in enumerate(ordered_spots(ex), 1):
        x, y = s.xy_mm
        prot = _num(s.protrusion_um, 2)
        rows.append({"spot": i, "x_um": _num(float(x) * 1000.0, 1), "y_um": _num(float(y) * 1000.0, 1),
                     "reaches_beyond_k-1_um": prot,
                     "past_the_allowed_step_um": _num(s.beyond_allowed_um, 2),
                     "slope_deg": _num(s.slope_deg, 1), "edge_um": _num(s.edge_len_um, 1),
                     "area_um2": _num(s.area_um2, 1),
                     "note": "" if prot is not None else "nothing below it on the layer under it (mid-air)"})
    return rows


def _polys(geom: Any) -> list:
    """Polygons inside any shapely geometry (Polygon, MultiPolygon, GeometryCollection); [] for None / empty."""
    if geom is None or getattr(geom, "is_empty", True):
        return []
    t = getattr(geom, "geom_type", "")
    if t == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out += _polys(g)
        return out
    return []


def _scaled(poly: Any, f: float = 1000.0) -> Any:
    from shapely import affinity
    return affinity.scale(poly, xfact=f, yfact=f, origin=(0.0, 0.0))


def _draw_polys(ax, geom: Any, *, face: Optional[str], edge: str, lw: float, alpha: float = 1.0, ls: str = "-",
                z: int = 2) -> None:
    for p in _polys(geom):
        path = _polygon_path(_scaled(p))
        if path is None:
            continue
        ax.add_patch(PathPatch(path, facecolor=face if face else "none", edgecolor=edge, lw=lw, alpha=alpha,
                               linestyle=ls, zorder=z))


def _draw_outline(ax, geom: Any, *, color: str, lw: float, ls: str = "-", z: int = 3) -> None:
    for p in _polys(geom):
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords) * 1000.0
            ax.plot(c[:, 0], c[:, 1], color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="round")


def _bounds_um(geoms: Sequence[Any], lines: Sequence[np.ndarray] = ()) -> Optional[tuple[float, float, float, float]]:
    xs, ys = [], []
    for g in geoms:
        for p in _polys(g):
            b = p.bounds
            xs += [b[0], b[2]]
            ys += [b[1], b[3]]
    for a in lines:
        if len(a):
            xs += [float(np.min(a[:, 0])), float(np.max(a[:, 0]))]
            ys += [float(np.min(a[:, 1])), float(np.max(a[:, 1]))]
    if not xs:
        return None
    return min(xs) * 1000.0, max(xs) * 1000.0, min(ys) * 1000.0, max(ys) * 1000.0


def _window(b: tuple[float, float, float, float], aspect: float, margin: float = 0.06
            ) -> tuple[float, float, float, float]:
    """Window around bounds b (µm) with the axes' aspect (width / height), equal scale on x and y."""
    x0, x1, y0, y1 = b
    w, h = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
    w, h = w * (1 + 2 * margin), h * (1 + 2 * margin)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2


def zoom_half_um(spot: Any, allowed_um: float) -> float:
    """Half the height (µm) of the zoom window on a spot: set by its NARROW width (2·area / perimeter) and the
    allowed step, not by its length — a facet sliver 2 µm wide and 100 µm long must show the step, not the
    whole sliver.  At least 8 µm, at most the spot's own extent + 2 allowed steps (ours, display only)."""
    poly = getattr(spot, "polygon", None)
    w = ext = 0.0
    for p in _polys(poly):
        w = max(w, 2.0 * p.area / max(p.length, 1e-12) * 1000.0)
        b = p.bounds
        ext = max(ext, (b[2] - b[0]) * 1000.0, (b[3] - b[1]) * 1000.0)
    if not w:
        w = math.sqrt(max(float(getattr(spot, "area_um2", 0.0) or 0.0), 0.0))
    prot = _num(getattr(spot, "protrusion_um", 0.0), 3) or 0.0
    half = max(8.0, 6.0 * w, 6.0 * allowed_um, 3.0 * prot)
    if ext:
        half = min(half, 0.5 * ext + 2.0 * allowed_um + 8.0)
    return half


def _style(ax) -> None:
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=TICK, labelsize=8)
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("x (µm)", color=TICK, fontsize=8)
    ax.set_ylabel("y (µm)", color=TICK, fontsize=8)
    ax.set_aspect("equal", adjustable="box")


def explain_png(ex: Any, *, flags: Sequence = (), deposits: Optional[dict] = None, title: str = "",
                size_px: tuple[int, int] = (1100, 520), dpi: int = 100) -> bytes:
    """PNG bytes of the explanation picture (see the module docstring).  `flags`: the plan's flags (those of
    layer ``ex.k`` with an xy and WARN / FAIL severity are marked).  `deposits`: optional
    ``{"k": [(n, 2) mm arrays], "below": [...]}`` drawn when the explanation has no cross-sections."""
    k = int(getattr(ex, "k", 0))
    sec, below = getattr(ex, "section", None), getattr(ex, "below", None)
    spots = ordered_spots(ex)
    allowed_um = float(getattr(ex, "allowed_step_um", 0.0) or 0.0)
    dz_um = float(getattr(ex, "layer_height_um", 0.0) or 0.0)
    two = bool(spots)
    w_px, h_px = size_px if two else (max(640, int(size_px[0] * 0.66)), size_px[1])
    if w_px == h_px:
        w_px += 1                                       # never square (see the module docstring)
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=BG)
    FigureCanvasAgg(fig)
    if two:
        ax = fig.add_axes((0.06, 0.26, 0.50, 0.62))
        axz = fig.add_axes((0.63, 0.26, 0.35, 0.62))
    else:
        ax, axz = fig.add_axes((0.09, 0.26, 0.86, 0.62)), None
    reach = None
    if below is not None and allowed_um > 0 and not getattr(below, "is_empty", True):
        try:
            reach = below.buffer(allowed_um / 1000.0, quad_segs=8)
        except Exception:                                # pragma: no cover - display only
            reach = None
    dep_k = [np.asarray(a, dtype=float) for a in ((deposits or {}).get("k") or [])]
    dep_b = [np.asarray(a, dtype=float) for a in ((deposits or {}).get("below") or [])]
    have_geom = bool(_polys(sec) or _polys(below))
    my_flags = [f for f in flags if getattr(f, "k", None) == k and getattr(f, "xy_mm", None) is not None
                and str(getattr(f.severity, "value", f.severity)).lower() in ("warn", "fail")]

    b0 = _bounds_um([sec, below], dep_k + dep_b)
    cell = max(0.06 * max((b0[1] - b0[0]) if b0 else 1.0, (b0[3] - b0[2]) if b0 else 1.0), 1e-6)

    def draw(a, zoom: bool) -> None:
        _style(a)
        if have_geom:
            _draw_polys(a, sec, face=SECTION_EDGE, edge="none", lw=0.0, alpha=0.12, z=1)
            _draw_polys(a, below, face=BELOW_FILL, edge=BELOW_EDGE, lw=0.6, alpha=0.55, z=2)
            if reach is not None:
                _draw_outline(a, reach, color=REACH_EDGE, lw=0.9 if zoom else 0.7, ls="--", z=5)
            _draw_outline(a, sec, color=SECTION_EDGE, lw=1.6 if zoom else 1.2, z=5)
        else:
            for arr in dep_b:
                a.plot(arr[:, 0] * 1000.0, arr[:, 1] * 1000.0, color=BELOW_EDGE, lw=1.0, ls="--", zorder=2)
            for arr in dep_k:
                a.plot(arr[:, 0] * 1000.0, arr[:, 1] * 1000.0, color=SECTION_EDGE, lw=1.4, zorder=4)
        for i, s in enumerate(spots, 1):
            _draw_polys(a, getattr(s, "polygon", None), face=SPOT_FILL, edge="#ff7b72", lw=0.8, alpha=0.85, z=3)
            x, y = float(s.xy_mm[0]) * 1000.0, float(s.xy_mm[1]) * 1000.0
            if i <= MAX_LABELS:
                a.plot([x], [y], marker="o", ms=13 if not zoom else 18, mfc="none", mec=SPOT_FILL, mew=1.4, zorder=6)
                a.annotate(str(i), (x, y), xytext=(7, 7), textcoords="offset points", color="#ffffff", fontsize=8,
                           fontweight="bold", zorder=7, clip_on=True,
                           bbox=dict(boxstyle="round,pad=0.15", fc=SPOT_FILL, ec="none", alpha=0.9))
        groups: dict = {}
        for f in my_flags:
            sev = str(getattr(f.severity, "value", f.severity)).lower()
            x, y = f.xy_mm[0] * 1000.0, f.xy_mm[1] * 1000.0
            a.plot([x], [y], marker="x", ms=8, mew=1.6, color=STATUS_COLOR[sev], zorder=6)
            g = groups.setdefault((round(x / cell), round(y / cell)), dict(x=x, y=y, sev=sev, codes={}))
            g["codes"][f.code] = g["codes"].get(f.code, 0) + 1
            if sev == "fail":
                g["sev"] = "fail"
        if not zoom:                                    # one label per cluster (6 % of the view), like the frames
            for g in groups.values():
                lab = ", ".join(c + (f" ×{n}" if n > 1 else "") for c, n in g["codes"].items())
                a.annotate(lab, (g["x"], g["y"]), xytext=(6, -11), textcoords="offset points",
                           color=STATUS_COLOR[g["sev"]], fontsize=7, zorder=7, clip_on=True,
                           bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.75))

    draw(ax, False)
    pos = ax.get_position()
    asp = (pos.width * w_px) / max(pos.height * h_px, 1)
    b = _bounds_um([sec, below], dep_k + dep_b)
    if b is None:
        ax.text(0.5, 0.5, "no cross-section and no deposits on this layer", transform=ax.transAxes, ha="center",
                va="center", color=TICK)
    else:
        x0, x1, y0, y1 = _window(b, asp)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
    ax.set_title(f"layer {k - 1} (grey) under layer {k} (blue outline)" if k > 0 else f"layer {k} (blue outline)",
                 color=TEXT, fontsize=9)
    handles = ([Patch(facecolor=BELOW_FILL, edgecolor=BELOW_EDGE, alpha=0.55, label=f"layer {k - 1} cross-section")]
               if _polys(below) else []) + [Line2D([], [], color=SECTION_EDGE, lw=1.4, label=f"layer {k} outline")]
    n_base = len(handles)
    if reach is not None:
        handles.append(Line2D([], [], color=REACH_EDGE, lw=0.9, ls="--",
                              label=f"reach limit: layer {k - 1} + {allowed_um:.2f} µm (ours)"))
    if spots:
        handles.append(Patch(facecolor=SPOT_FILL, edgecolor="#ff7b72", label="flagged overhang spots (numbered as in the table)"))
    if my_flags:
        handles.append(Line2D([], [], color=STATUS_COLOR["fail"], marker="x", ls="none", label="flags of this layer"))
    if not have_geom and (dep_k or dep_b):
        handles = [Line2D([], [], color=BELOW_EDGE, lw=1.0, ls="--", label=f"layer {k - 1} deposits"),
                   Line2D([], [], color=SECTION_EDGE, lw=1.4, label=f"layer {k} deposits")] + handles[n_base:]
    # one row under the axes (inside the axes it covered the geometry it explains)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.05), ncol=min(len(handles), 3),
               fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.9)
    if axz is not None:
        s1 = spots[0]
        draw(axz, True)
        cx, cy = float(s1.xy_mm[0]) * 1000.0, float(s1.xy_mm[1]) * 1000.0
        half = zoom_half_um(s1, allowed_um)
        posz = axz.get_position()
        aspz = (posz.width * w_px) / max(posz.height * h_px, 1)
        axz.set_xlim(cx - half * aspz, cx + half * aspz)
        axz.set_ylim(cy - half, cy + half)
        if _num(s1.protrusion_um, 2) is None:
            ztitle = f"zoom on spot 1: nothing below it on layer {k - 1}\n(it would start in mid-air)"
        else:
            ztitle = (f"zoom on spot 1: {s1.protrusion_um:.2f} µm beyond layer {k - 1}\n"
                      f"({s1.beyond_allowed_um:+.2f} µm vs the allowed {allowed_um:.2f} µm per layer)")
        axz.set_title(ztitle, color=TEXT, fontsize=9)
        if len(spots) > 1:
            axz.text(0.01, 0.01, f"{len(spots)} spots in all", transform=axz.transAxes, color=TICK, fontsize=7)
    sev = str(getattr(ex, "severity", "") or "").upper()
    codes = ", ".join(getattr(ex, "codes", ()) or ())
    head = title or f"layer {k} · z = {float(getattr(ex, 'z_mm', 0.0)) * 1000:.1f} µm"
    fig.suptitle(f"{head} · {sev}" + (f" · {codes}" if codes else ""), color=TEXT, fontsize=11, x=0.02, ha="left",
                 y=0.975)
    if allowed_um > 0 and dz_um > 0:
        crit = math.degrees(math.atan(dz_um / allowed_um))
        fig.text(0.02, 0.02, f"allowed step per layer = layer height / tan(critical) = {dz_um:g} µm / tan "
                             f"{crit:.0f}° = {allowed_um:.2f} µm (ours; the layer height is your [ASSUMED] estimate)",
                 color=TICK, fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG, dpi=dpi)
    return buf.getvalue()


__all__ = ["explain_png", "spot_rows", "ordered_spots", "zoom_half_um", "fmt_um"]
