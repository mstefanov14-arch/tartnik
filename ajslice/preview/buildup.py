"""
ajslice.preview.buildup — the 3D build-up view of the PLANNED deposits (v0.4, module).

process rule: "the layer slider should also drive a 3D view that builds the scaled part layer by layer"
(the 2D slice view stays).  What is drawn, in µm, with equal-aspect axes fixed to the whole plan (the view
does not jump while the slider moves):

* a pillar layer → the Arc the .lsp draws: a ring of radius ArcR (``Column.radius_mm``) around the column
  centre, ``arc_sweep_deg`` (350°) long, starting at k × ``arc_rotation_deg`` (k global, as ``lisp.emit``) — the
  printed disc is Ø 2·ArcR (process rule), so no droplet is added;
* a path (wall, outline, fill, raster) → its polyline with the bulges expanded (``frames.path_polyline``);
* layer k at z = k × layer height (the user's ``[ASSUMED]`` estimate), every layer from 0 up to the
  slider's k (cumulative); the current layer thick and bright; layers whose status
  (``progress.LayerStatus`` of the FULL slice) is WARN / FAIL in amber / red, printable layers blue
  (darker = lower); a ruler beside the part marks the WARN / FAIL layers up to k, whatever is drawn;
* optionally a translucent ghost of the scaled mesh (the mesh the pipeline sliced, display-decimated);
* optionally the overhang spots of layer k (``explain.OverhangSpot``) as numbered red markers.

Speed (user/process vase: 375 layers, 8,663 paths; the test plate: 456 layers, 1,652 paths):
:func:`build_buildup_data` expands every layer ONCE into one float32 (x, y, z) array with per-layer offsets
(NaN rows separate features; plotly ≥ 6 sends float32 arrays as base64), simplified by a display
tolerance; :func:`buildup_figure` only slices and concatenates those arrays into a few traces.  When the
layers below k hold more than ``max_points`` vertices only every s-th of them is drawn (s = the smallest
stride that fits; layer k, and the ruler, always complete) and the figure says so.  Display only: the plan,
every count and every export are unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np


def _go():
    """plotly, imported when a figure is built (v0.8: the desktop app uses the data functions only)."""
    import plotly.graph_objects as go
    return go

from ..model import BuildPlan
from .frames import BG, GRID, STATUS_COLOR, TEXT, TICK, path_polyline

MAX_POINTS = 150_000        # vertices drawn for the layers below k (display budget, ours — measured in the notes)
RING_SEGMENTS = 24          # segments of one pillar Arc ring in the view (display only)
GHOST_FACES = 12_000        # faces of the translucent mesh ghost (display only; vertex clustering)
CURRENT_COLOR = "#FFFFFF"   # the layer on the slider, when it is printable (layer-current token: White)
OK_SCALE = [[0.0, "#5A5B5E"], [1.0, "#B5B6B8"]]   # printable layers, dark (bottom) → light (top): neutral greys (ours, brief §4.3)
OK_SWATCH = "#8C8C8F"       # legend swatch of the printable layers (a colour-scaled line has none of its own)
BELOW_COLOR = {"warn": "#B07D0E", "fail": "#941120"}   # WARN / FAIL layers below k: darker than layer k's own colour
RULER_TRACK = "#2E2E2E"
GHOST_COLOR = "#8C8C8F"
_SEV = {"ok": 0, "info": 0, "warn": 1, "fail": 2}


@dataclass
class BuildupData:
    """Per-layer vertex arrays of a plan, built once (µm)."""
    name: str
    n_layers: int
    dz_um: float
    pts: np.ndarray                       # (M, 3) float32: x, y, z = k·dz; a NaN row ends every feature
    off: np.ndarray                       # (n_layers + 1,) int64: layer k = pts[off[k]:off[k+1]]
    status: list[str]                     # per layer: "ok" | "info" | "warn" | "fail"
    codes: list[tuple[str, ...]]          # per layer: WARN / FAIL codes
    n_features: np.ndarray                # per layer: rings + paths
    raw_points: int                       # vertices before the display tolerance (ours)
    tol_um: float                         # display simplification tolerance (0 = none)
    bounds_um: tuple[float, float, float, float]    # x0, x1, y0, y1 of the deposits (and the ghost)
    z_top_um: float
    ghost: Optional[dict] = None          # x, y, z (float32 µm), i, j, k (int32), note, n_faces, n_faces_full
    notes: list[str] = field(default_factory=list)

    @property
    def n_points(self) -> int:
        return int(self.off[-1])


def _sev(v: Any) -> str:
    s = str(getattr(v, "value", v)).lower()
    return s if s in _SEV else "ok"


def _statuses(plan: BuildPlan, layer_status: Optional[Sequence]) -> tuple[list[str], list[tuple]]:
    n = plan.n_layers
    sev, codes = ["ok"] * n, [()] * n
    for s in layer_status or ():
        k = int(getattr(s, "k", -1))
        if 0 <= k < n:
            sev[k] = _sev(getattr(s, "severity", "ok"))
            codes[k] = tuple(getattr(s, "codes", ()) or ())
    return sev, codes


def ring_points(cx: float, cy: float, r: float, start_deg: float, sweep_deg: float = 350.0,
                n: int = RING_SEGMENTS) -> np.ndarray:
    """(n + 1, 2) points of an Arc: centre (cx, cy), radius r, from start_deg counter-clockwise by sweep_deg."""
    a = np.radians(start_deg) + np.linspace(0.0, np.radians(sweep_deg), n + 1)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _simplify(lines: list[np.ndarray], tol_mm: float) -> list[np.ndarray]:
    """Douglas–Peucker per polyline (shapely, vectorised); end points kept, closed rings stay closed."""
    if tol_mm <= 0 or not lines:
        return lines
    import shapely
    idx = [i for i, a in enumerate(lines) if len(a) > 3]
    if not idx:
        return lines
    lens = np.array([len(lines[i]) for i in idx])
    geoms = shapely.linestrings(np.vstack([lines[i] for i in idx]), indices=np.repeat(np.arange(len(idx)), lens))
    simp = shapely.simplify(geoms, tol_mm, preserve_topology=False)
    out = list(lines)
    for i, g in zip(idx, simp):
        c = shapely.get_coordinates(g)
        if len(c) >= 2:
            out[i] = c
    return out


def build_buildup_data(plan: BuildPlan, layer_status: Optional[Sequence] = None, mesh: Any = None, *,
                       tol_um: Optional[float] = None, ghost_faces: int = GHOST_FACES,
                       ring_segments: int = RING_SEGMENTS) -> BuildupData:
    """Expand every layer of `plan` once.  `mesh` (``.vertices`` / ``.faces`` in the plan's mm frame, e.g. the
    app's MeshView of ``SliceResult.mesh``) gives the ghost.  `tol_um` = display simplification tolerance;
    None → span / 3000, at least 0.05 µm (ours: far below a line width at any zoom the view allows)."""
    p = plan.profile
    n = plan.n_layers
    dz_mm = p.layer_height_mm
    sev, codes = _statuses(plan, layer_status)
    per_layer: list[list[np.ndarray]] = [[] for _ in range(max(n, 0))]
    rot, sweep = float(p.arc_rotation_deg), float(p.arc_sweep_deg)
    for c in plan.columns:
        r = float(c.radius_mm)
        for (k, x, y) in c.centers:
            # v0.8: a drop growth matching leaves out (extra_drops[k] = -1) is not drawn — the .lsp does not print it
            if 0 <= k < n and int(c.extra_drops.get(k, 0)) > -1:
                per_layer[k].append(ring_points(x, y, c.radius_at(k) if c.radii else r, (k * rot) % 360.0, sweep,
                                                ring_segments))                  # v1.6 (work-package): its size per layer
    paths_by_layer: list[list[np.ndarray]] = [[] for _ in range(max(n, 0))]
    for pf in plan.paths:
        if 0 <= pf.k < n:
            pts = path_polyline(pf)
            if pts.shape[0] >= 2:
                paths_by_layer[pf.k].append(np.asarray(pts, dtype=float))
    raw = sum(len(a) for L in per_layer for a in L) + sum(len(a) for L in paths_by_layer for a in L)
    # bounds (mm) of every deposit
    xs, ys = [], []
    for L in (*per_layer, *paths_by_layer):
        for a in L:
            xs += [float(a[:, 0].min()), float(a[:, 0].max())]
            ys += [float(a[:, 1].min()), float(a[:, 1].max())]
    span_mm = (max(xs) - min(xs), max(ys) - min(ys)) if xs else (1e-3, 1e-3)
    if tol_um is None:
        tol_um = max(0.05, 1000.0 * max(span_mm) / 3000.0)
    tol_mm = float(tol_um) / 1000.0
    all_paths = [a for L in paths_by_layer for a in L]
    simp = _simplify(all_paths, tol_mm)
    it = iter(simp)
    for k in range(n):
        per_layer[k] += [next(it) for _ in paths_by_layer[k]]
    blocks: list[np.ndarray] = []
    off = np.zeros(n + 1, dtype=np.int64)
    nfeat = np.zeros(n, dtype=np.int64)
    nan = np.full((1, 3), np.nan, dtype=np.float32)
    for k in range(n):
        z = k * p.layer_height_um
        parts = []
        for a in per_layer[k]:
            b = np.empty((len(a), 3), dtype=np.float32)
            b[:, 0] = a[:, 0] * 1000.0
            b[:, 1] = a[:, 1] * 1000.0
            b[:, 2] = z
            parts += [b, nan]
        nfeat[k] = len(per_layer[k])
        blk = np.vstack(parts) if parts else np.zeros((0, 3), dtype=np.float32)
        blocks.append(blk)
        off[k + 1] = off[k] + len(blk)
    pts = np.vstack(blocks) if blocks and off[-1] else np.zeros((0, 3), dtype=np.float32)
    if xs:
        bx = [min(xs) * 1000.0, max(xs) * 1000.0, min(ys) * 1000.0, max(ys) * 1000.0]
    else:
        bx = [-500.0, 500.0, -500.0, 500.0]
    notes: list[str] = []
    ghost = _ghost(plan, mesh, ghost_faces) if mesh is not None else None
    if ghost is not None:
        bx = [min(bx[0], ghost["bounds"][0]), max(bx[1], ghost["bounds"][1]),
              min(bx[2], ghost["bounds"][2]), max(bx[3], ghost["bounds"][3])]
        notes.append(ghost["note"])
    z_top = max(n * p.layer_height_um, float(ghost["z_top"]) if ghost else 0.0, 1e-3)
    return BuildupData(name=plan.name, n_layers=n, dz_um=float(p.layer_height_um), pts=pts, off=off, status=sev,
                       codes=codes, n_features=nfeat, raw_points=int(raw), tol_um=float(tol_um),
                       bounds_um=tuple(bx), z_top_um=float(z_top), ghost=ghost, notes=notes)


def _ghost(plan: BuildPlan, mesh: Any, max_faces: int) -> Optional[dict]:
    """The scaled mesh in the view's frame: µm, z measured from the slicer's base (the bottom of layer 0)."""
    try:
        v = np.asarray(mesh.vertices, dtype=float)
        f = np.asarray(mesh.faces, dtype=np.int64)
    except Exception:
        return None
    if v.size == 0 or f.size == 0:
        return None
    from .mesh3d import cluster_decimate
    v2, f2, _, cell = cluster_decimate(v, f, None, max_faces)
    if plan.layers:
        base = float(plan.layers[0].z_mm) - plan.profile.layer_height_mm / 2.0
    else:
        base = float(v[:, 2].min())
    xyz = np.empty((len(v2), 3), dtype=np.float32)
    xyz[:, 0], xyz[:, 1], xyz[:, 2] = v2[:, 0] * 1000.0, v2[:, 1] * 1000.0, (v2[:, 2] - base) * 1000.0
    note = (f"ghost: the scaled mesh, {len(f2):,} of {len(f):,} faces (vertex clustering, display only)"
            if cell else f"ghost: the scaled mesh, {len(f):,} faces")
    return dict(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], i=f2[:, 0].astype(np.int32), j=f2[:, 1].astype(np.int32),
                k=f2[:, 2].astype(np.int32), n_faces=int(len(f2)), n_faces_full=int(len(f)), note=note,
                bounds=(float(xyz[:, 0].min()), float(xyz[:, 0].max()), float(xyz[:, 1].min()),
                        float(xyz[:, 1].max())), z_top=float(xyz[:, 2].max()))


def status_runs(status: Sequence[str], k_max: Optional[int] = None) -> list[tuple[int, int, str]]:
    """(k0, k1, 'warn' | 'fail') runs of consecutive layers with the same WARN / FAIL status, up to k_max."""
    n = len(status) if k_max is None else min(len(status), k_max + 1)
    out: list[tuple[int, int, str]] = []
    k = 0
    while k < n:
        s = status[k]
        if s not in ("warn", "fail"):
            k += 1
            continue
        j = k
        while j + 1 < n and status[j + 1] == s:
            j += 1
        out.append((k, j, s))
        k = j + 1
    return out


def pick_stride(data: BuildupData, k: int, max_points: int = MAX_POINTS) -> int:
    """Smallest stride s ≥ 1 such that layers 0, s, 2s, … below k hold at most `max_points` vertices."""
    below = int(data.off[k] - data.off[0]) if k > 0 else 0
    if below <= max_points:
        return 1
    s = max(2, int(math.ceil(below / max_points)))
    while s < k:
        idx = np.arange(0, k, s)
        if int((data.off[idx + 1] - data.off[idx]).sum()) <= max_points:
            return s
        s += 1
    return max(1, k)


def _gather(data: BuildupData, layers: Sequence[int]) -> np.ndarray:
    if not len(layers):
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate([data.pts[data.off[j]:data.off[j + 1]] for j in layers], axis=0)


def buildup_figure(data: BuildupData, k: int, *, show_ghost: bool = True, max_points: int = MAX_POINTS,
                   spots: Optional[Sequence] = None, uirevision: Any = None, title: Optional[str] = None,
                   height: int = 520) -> tuple[go.Figure, dict]:
    """The build-up to layer k (cumulative).  Returns (figure, info): info = k, stride, shown (layers drawn
    below k), points (vertices sent), simplified (bool), note (the on-screen "display simplified" line, '' if
    nothing was left out or simplified), counts per status of the layers up to k."""
    go = _go()
    n = data.n_layers
    k = int(min(max(k, 0), max(n - 1, 0)))
    stride = pick_stride(data, k, max_points)
    below = list(range(0, k, stride))
    groups: dict[str, list[int]] = {"ok": [], "warn": [], "fail": []}
    for j in below:
        groups["fail" if data.status[j] == "fail" else "warn" if data.status[j] == "warn" else "ok"].append(j)
    traces: list = []
    counts = {s: sum(1 for j in range(k + 1) if (data.status[j] if data.status[j] in ("warn", "fail") else "ok") == s)
              for s in ("ok", "warn", "fail")}
    n_pts = 0
    ok = _gather(data, groups["ok"])
    if len(ok):
        n_pts += len(ok)
        name = f"printable layers below k ({len(groups['ok']):,} drawn)"
        traces.append(go.Scatter3d(
            x=ok[:, 0], y=ok[:, 1], z=ok[:, 2], mode="lines", hoverinfo="skip", name=name, legendgroup="ok",
            showlegend=False,
            line=dict(color=ok[:, 2], colorscale=OK_SCALE, cmin=0.0, cmax=max(data.z_top_um, 1e-3), width=2)))
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", name=name, legendgroup="ok",
                                   line=dict(color=OK_SWATCH, width=3), hoverinfo="skip"))
    for s in ("warn", "fail"):
        arr = _gather(data, groups[s])
        if len(arr):
            n_pts += len(arr)
            traces.append(go.Scatter3d(x=arr[:, 0], y=arr[:, 1], z=arr[:, 2], mode="lines", hoverinfo="skip",
                                       name=f"layers below k with {s.upper()} ({len(groups[s]):,} drawn)",
                                       line=dict(color=BELOW_COLOR[s], width=2.5)))
    cur = _gather(data, [k]) if n else np.zeros((0, 3), dtype=np.float32)
    cs = data.status[k] if n else "ok"
    if len(cur):
        n_pts += len(cur)
        traces.append(go.Scatter3d(
            x=cur[:, 0], y=cur[:, 1], z=cur[:, 2], mode="lines", hoverinfo="skip",
            name=f"layer {k:,} (on the slider" + (f", {cs.upper()})" if cs in ("warn", "fail") else ")"),
            line=dict(color=STATUS_COLOR[cs] if cs in ("warn", "fail") else CURRENT_COLOR, width=7)))
    # overhang spots of layer k (explain.OverhangSpot), numbered as in the "why" panel
    if spots:
        sx, sy, txt, hov = [], [], [], []
        for i, sp in enumerate(spots, 1):
            x, y = sp.xy_mm
            sx.append(x * 1000.0)
            sy.append(y * 1000.0)
            txt.append(str(i))
            pr = float(sp.protrusion_um)
            hov.append(f"spot {i}: reaches {pr:.2f} µm beyond layer {k - 1} ({float(sp.beyond_allowed_um):+.2f} µm vs "
                       f"the allowed step), slope {float(sp.slope_deg):.1f}°" if math.isfinite(pr) else
                       f"spot {i}: nothing below it on layer {k - 1} (mid-air)")
        traces.append(go.Scatter3d(x=sx, y=sy, z=[k * data.dz_um] * len(sx), mode="markers+text", text=txt,
                                   textposition="top center", hovertext=hov, hoverinfo="text",
                                   textfont=dict(color=STATUS_COLOR["fail"], size=12),
                                   marker=dict(color=STATUS_COLOR["fail"], size=5, symbol="diamond"),
                                   name="overhang spots of layer k (numbered)"))
    x0, x1, y0, y1 = data.bounds_um
    span = max(x1 - x0, y1 - y0, 1e-3)
    pad = 0.06 * span
    # the ruler: every WARN / FAIL layer up to k (complete, whatever the stride), the slider's k marked; at the
    # back-right corner of the box (the default camera looks from the front-right: a ruler there stood in front)
    rx, ry = x1 + pad, y1 + pad
    traces.append(go.Scatter3d(x=[rx, rx], y=[ry, ry], z=[0.0, max(n * data.dz_um, 1e-3)], mode="lines",
                               line=dict(color=RULER_TRACK, width=8), hoverinfo="skip", showlegend=False))
    for s in ("warn", "fail"):
        rz, rt = [], []
        runs = [r for r in status_runs(data.status, k) if r[2] == s]
        for (a, b, _) in runs:
            lab = f"k {a}–{b} {s.upper()}"
            rz += [a * data.dz_um, (b + 1) * data.dz_um, None]
            rt += [lab, lab, ""]
        if runs:
            traces.append(go.Scatter3d(x=[rx] * len(rz), y=[ry] * len(rz), z=rz, mode="lines", text=rt,
                                       hoverinfo="text", line=dict(color=STATUS_COLOR[s], width=10),
                                       name=f"ruler: {s.upper()} layers up to k ({len(runs)} run"
                                            f"{'s' if len(runs) != 1 else ''})"))
    traces.append(go.Scatter3d(x=[rx], y=[ry], z=[k * data.dz_um], mode="markers", hoverinfo="text",
                               text=[f"layer {k}"], marker=dict(color=CURRENT_COLOR, size=5, symbol="diamond"),
                               showlegend=False))
    if show_ghost and data.ghost is not None:
        g = data.ghost
        traces.insert(0, go.Mesh3d(x=g["x"], y=g["y"], z=g["z"], i=g["i"], j=g["j"], k=g["k"], color=GHOST_COLOR,
                                   opacity=0.13, flatshading=True, hoverinfo="skip", name="scaled STL (ghost)",
                                   showlegend=True))
    fig = go.Figure(data=traces)
    zt = max(data.z_top_um, 1e-3)
    xr, yr, zr = (x0 - pad, x1 + 2 * pad), (y0 - pad, y1 + 2 * pad), (0.0, zt * 1.02)
    sx_, sy_, sz_ = xr[1] - xr[0], yr[1] - yr[0], zr[1] - zr[0]
    m = max(sx_, sy_, sz_)
    axis = dict(backgroundcolor=BG, gridcolor=GRID, zerolinecolor=GRID, color=TICK)
    simplified = stride > 1
    note_parts = []
    if stride > 1:
        note_parts.append(f"every {stride}th layer below k drawn ({len(below):,} of {k:,})")
    if data.tol_um > 0 and data.raw_points > 0:
        note_parts.append(f"polylines simplified to {data.tol_um:.2g} µm")
    note = ("display simplified: " + "; ".join(note_parts) + " — the plan and every count are unchanged"
            if simplified else (f"display: polylines simplified to {data.tol_um:.2g} µm (the plan is unchanged)"
                                if note_parts else ""))
    ttl = title or f"build-up to layer {k:,} of {max(n - 1, 0):,} · z = {k * data.dz_um:,.1f} µm"
    sub = f"{data.name} · z = k × {data.dz_um:g} µm layer height [ASSUMED]" + (f" · {note}" if simplified else "")
    fig.update_layout(
        title=dict(text=ttl + f"<br><span style='font-size:10px;color:{TICK}'>{sub}</span>",
                   font=dict(color=TEXT, size=13), x=0.02),
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TEXT), height=height,
        margin=dict(l=24, r=8, t=56, b=8),
        legend=dict(font=dict(color=TEXT, size=10), bgcolor="rgba(30,34,40,0.8)", bordercolor=GRID, borderwidth=1,
                    orientation="h", x=0.0, y=0.0, xanchor="left", yanchor="top"),
        uirevision=uirevision if uirevision is not None else data.name,
        scene=dict(xaxis=dict(range=list(xr), title="x (µm)", **axis), yaxis=dict(range=list(yr), title="y (µm)", **axis),
                   zaxis=dict(range=list(zr), title="z (µm)", **axis), aspectmode="manual",
                   aspectratio=dict(x=sx_ / m, y=sy_ / m, z=sz_ / m),
                   domain=dict(x=[0.06, 1.0], y=[0.0, 1.0]), camera=dict(eye=dict(x=0.95, y=-1.1, z=0.7))))
    info = dict(k=k, stride=stride, shown=len(below), points=int(n_pts), simplified=simplified, note=note,
                counts=counts, tol_um=data.tol_um, raw_points=data.raw_points, n_points=data.n_points)
    return fig, info


__all__ = ["BuildupData", "build_buildup_data", "buildup_figure", "pick_stride", "ring_points", "status_runs",
           "MAX_POINTS"]
