"""
ajslice.preview.mesh3d — plotly 3D views.

* :func:`mesh_figure` — the loaded STL as a Mesh3d, faces coloured red where
  ``face_mask`` is True (``OverhangReport.face_mask``: down-facing faces whose
  inclination acos(n·−Z) from the substrate is below the critical angle, faces
  on the substrate excluded) and steel grey elsewhere.  The fraction quoted in
  the title is the AREA fraction from the overhang report when given (the
  quantity), not the face count.
* :func:`plan_figure_3d` — a cheap "what AutoLISP will build" view of a
  BuildPlan: every column as a 3D polyline through its arc centres at
  z = k × layer_height, coloured by its minimum lean angle; every path feature
  as a flat line at its own z; (v0.3) failing layers of the full slice as red /
  amber bands (their paths in the status colour + a layer-status ruler).  The upload preview of the app uses
  :func:`mesh_figure` on the mesh AS LOADED (red = faces below the critical angle).

Both functions return a :class:`plotly.graph_objects.Figure` with an equal
aspect ratio and the AutoCAD-like dark theme used by the layer sweep.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _go():
    """plotly, imported when a figure is built (v0.8: the desktop app uses cluster_decimate only)."""
    import plotly.graph_objects as go
    return go

from ..model import BuildPlan
from .frames import BG, GRID, PATH_COLOR, STATUS_COLOR, TEXT, TICK, column_status, index_flags, path_polyline

STEEL = "#E0E0E0"           # Steel Gray (CMU) — supported / up-facing faces
OVERHANG = STATUS_COLOR["fail"]   # faces below the critical angle = the fail colour (Scots Rose)


def _scene(ranges: Sequence[tuple[float, float]], z_title: str = "z (mm)", unit: str = "mm") -> dict:
    """Equal-aspect scene dict with a cubic bounding range (axis titles in `unit`)."""
    (x0, x1), (y0, y1), (z0, z1) = ranges
    span = max(x1 - x0, y1 - y0, z1 - z0, 1e-6)
    axes = {}
    for name, lo, hi, title in (("xaxis", x0, x1, f"x ({unit})"), ("yaxis", y0, y1, f"y ({unit})"),
                                ("zaxis", z0, z1, z_title)):
        c = (lo + hi) / 2.0
        axes[name] = dict(range=[c - span / 2.0, c + span / 2.0], backgroundcolor=BG, gridcolor=GRID,
                          zerolinecolor=GRID, color=TICK, title=title)
    axes["aspectmode"] = "cube"
    return axes


def _layout(title: str, scene: dict) -> dict:
    return dict(title=dict(text=title, font=dict(color=TEXT, size=14), x=0.02),
                paper_bgcolor=BG, plot_bgcolor=BG, scene=scene, margin=dict(l=0, r=0, t=36, b=0),
                legend=dict(font=dict(color=TEXT), bgcolor=BG, bordercolor=GRID, borderwidth=1),
                font=dict(color=TEXT))


# --------------------------------------------------------------------------- #
# STL mesh
# --------------------------------------------------------------------------- #
def cluster_decimate(vertices: np.ndarray, faces: np.ndarray, face_mask: Optional[np.ndarray] = None,
                     max_faces: int = 150_000) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """Display-only simplification by vertex clustering: vertices are snapped to a cubic grid (cell
    side `cell`), each occupied cell becomes one vertex (the mean of its members), faces that collapse
    or repeat are dropped.  The grid is coarsened until at most `max_faces` faces remain.  Unlike
    picking every n-th face this keeps the surface closed, so a decimated model still LOOKS like the
    file.  A merged face keeps the overhang mark if any of the faces it stands for had it.
    Returns (vertices, faces, mask, cell) — cell = 0.0 when nothing had to be removed."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    m = None if face_mask is None else np.asarray(face_mask, dtype=bool)
    if f.shape[0] <= max_faces or v.size == 0:
        return v, f, m, 0.0
    lo = v.min(axis=0)
    span = float((v.max(axis=0) - lo).max()) or 1.0
    res = max(8, int(np.sqrt(max_faces) * 1.6))
    while True:
        cell = span / res
        key = np.floor((v - lo) / cell).astype(np.int64)
        r = int(key.max()) + 1
        flat = (key[:, 0] * r + key[:, 1]) * r + key[:, 2]
        _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        nv = np.column_stack([np.bincount(inv, weights=v[:, i]) for i in range(3)]) / counts[:, None]
        nf = inv[f]
        keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        nf = nf[keep]
        nm = None if m is None else m[keep]
        _, first, grp = np.unique(np.sort(nf, axis=1), axis=0, return_index=True, return_inverse=True)
        grp = grp.reshape(-1)
        if nm is not None:
            agg = np.zeros(len(first), dtype=bool)
            np.logical_or.at(agg, grp, nm)
            nm = agg
        nf = nf[first]
        if nf.shape[0] <= max_faces or res <= 8:
            return nv, nf, nm, cell
        res = max(8, int(res * 0.8))


def mesh_figure(mesh, face_mask: Optional[np.ndarray] = None, title: str = "",
                max_faces: int = 150_000, area_fraction: Optional[float] = None,
                critical_deg: Optional[float] = None, unit: str = "mm") -> go.Figure:
    """Mesh3d of a trimesh-like object (``.vertices`` (n,3), ``.faces`` (m,3)).

    Faces where ``face_mask`` is True are drawn red (overhang); the rest steel
    grey.  Meshes above ``max_faces`` are simplified for display only by vertex
    clustering (:func:`cluster_decimate`; v0.2 subsampled every n-th face, which
    left the surface full of holes), so the figure stays responsive in a browser.
    ``area_fraction`` / ``critical_deg`` (from the overhang report, computed on
    the FULL mesh) go into the title; without them the title quotes the
    face-count fraction and says so.
    ``unit`` = "mm" (the file as loaded, file units read as mm) or "µm" (v0.4.2: the mesh as sliced, in the units of
    the 3D build-up and every other number of the result; the vertices are mm and are drawn × 1000).
    """
    go = _go()
    k_unit = 1000.0 if unit == "µm" else 1.0
    v0 = np.asarray(mesh.vertices, dtype=float) * k_unit
    f0 = np.asarray(mesh.faces, dtype=int)
    mask = None if face_mask is None else np.asarray(face_mask, dtype=bool)
    if mask is not None and mask.shape[0] != f0.shape[0]:
        mask = None
    v, f, mask, cell = cluster_decimate(v0, f0, mask, max_faces)
    note = ""
    if cell:
        note = (f" (display simplified to {f.shape[0]:,} of {f0.shape[0]:,} faces by vertex clustering, "
                f"cell {cell * 1000 / k_unit:.3g} µm; every number uses all faces)")
    crit_txt = f"{critical_deg:g}°" if critical_deg is not None else "the critical angle"
    if mask is not None and mask.shape[0] == f.shape[0]:
        facecolor = np.where(mask, OVERHANG, STEEL)
        if area_fraction is not None:
            sub = f" — {area_fraction:.2%} of surface area below {crit_txt}"
        else:
            frac = float(mask.mean()) if mask.size else 0.0
            sub = f" — {frac:.1%} of faces (by count) below {crit_txt}"
    else:
        facecolor = np.full(f.shape[0], STEEL)
        sub = ""
    tr = go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                   facecolor=facecolor, flatshading=True, opacity=1.0, name="STL",
                   lighting=dict(ambient=0.45, diffuse=0.8, specular=0.15, roughness=0.6),
                   lightposition=dict(x=100, y=200, z=300), hoverinfo="skip")
    fig = go.Figure(data=[tr])
    if mask is not None:                                # colour key (Mesh3d has no legend of its own)
        for color, label in ((OVERHANG, f"overhang: below {crit_txt}"), (STEEL, "supported / up-facing")):
            fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name=label,
                                       marker=dict(size=8, color=color, symbol="square"), showlegend=True))
    if v.size:
        ranges = [(float(v[:, i].min()), float(v[:, i].max())) for i in range(3)]
    else:
        ranges = [(0.0, 1.0)] * 3
    fig.update_layout(**_layout((title or "STL") + sub, _scene(ranges, z_title=f"z ({unit})", unit=unit)))
    if note:   # display-only decimation, said under the title (at the bottom it ran into the axis labels)
        fig.update_layout(title_text=f"{fig.layout.title.text}<br><span style='font-size:10px;color:{TICK}'>"
                                     f"{note.strip(' ()')}</span>", margin=dict(l=0, r=0, t=54, b=0))
    return fig


# --------------------------------------------------------------------------- #
# BuildPlan
# --------------------------------------------------------------------------- #
def _lean_color(min_lean: float, crit: float) -> str:
    if min_lean < crit:
        return STATUS_COLOR["fail"]
    if min_lean < crit + 10.0:
        return STATUS_COLOR["warn"]
    return STATUS_COLOR["ok"]


def layer_severity_map(failure_ranges: Optional[Sequence] = None,
                       layer_status: Optional[Sequence] = None) -> dict[int, str]:
    """k → 'warn' | 'fail' for every layer in a failure range: the layer's own status when given
    (``progress.LayerStatus``), else the range's severity."""
    out: dict[int, str] = {}
    for s in layer_status or ():
        sev = str(getattr(s.severity, "value", s.severity))
        if sev in ("warn", "fail"):
            out[int(s.k)] = sev
    if layer_status:
        return out
    for r in failure_ranges or ():
        sev = str(getattr(r.severity, "value", r.severity))
        for k in range(int(r.k0), int(r.k1) + 1):
            out[k] = sev
    return out


def _ruler_traces(ranges: Sequence, dz: float, x: float, y: float, z_top: float) -> list:
    """The layer-status ruler of the 3D view: a vertical bar beside the plan, grey over the whole build
    height, with a red (FAIL) / amber (WARN) band over the z span of every failure range
    (layers k0..k1 → z = k0·dz … (k1+1)·dz, the plot's z = k × layer height)."""
    go = _go()
    out = [go.Scatter3d(x=[x, x], y=[y, y], z=[0.0, z_top], mode="lines", line=dict(color=GRID, width=10),
                        hoverinfo="skip", showlegend=False)]
    for sev in ("fail", "warn"):
        xs, ys, zs, text = [], [], [], []
        rs = [r for r in ranges if str(getattr(r.severity, "value", r.severity)) == sev]
        for r in rs:
            za, zb = r.k0 * dz, (r.k1 + 1) * dz
            lab = f"k {r.k0}–{r.k1} {sev.upper()}: {', '.join(r.codes)}"
            xs += [x, x, None]; ys += [y, y, None]; zs += [za, zb, None]; text += [lab, lab, ""]
        if rs:
            out.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=STATUS_COLOR[sev], width=12),
                                    text=text, hoverinfo="text",
                                    name=f"layers with {sev.upper()} ({len(rs)} range{'s' if len(rs) != 1 else ''})"))
    return out


def plan_figure_3d(plan: BuildPlan, title: str = "", max_paths: int = 400,
                   failure_ranges: Optional[Sequence] = None,
                   layer_status: Optional[Sequence] = None) -> go.Figure:
    """Columns as 3D polylines (x, y, k × layer_height) coloured per layer from the flags at that k,
    path features as flat lines at their z.  Uses one Scatter3d per colour
    group (None-separated) so even thousands of columns stay cheap.

    v0.3: failing layers (``failure_ranges`` / ``layer_status`` of the FULL slice) are drawn as red
    (FAIL) / amber (WARN) bands: the path features of those layers in the status colour, and a
    layer-status ruler beside the plan with one band per failure range (translucent slabs across the
    whole plan were tried first: on a model failing on most layers they merge into one opaque block)."""
    go = _go()
    p = plan.profile
    dz = p.layer_height_mm
    traces: list[go.Scatter3d] = []
    xs_all: list[float] = []
    ys_all: list[float] = []
    zs_all: list[float] = []

    # ---- columns, coloured per LAYER from the flag index (feature id, k): a column is red / amber only on
    #      the layers where it has a FAIL / WARN flag, its printable layers stay green (blind v0.3, 3.5).
    #      A step k-1 → k takes the status of layer k; a flagged layer gets a marker as well, so a flag on
    #      a column's first layer (no step into it) still shows.
    flag_idx = index_flags(plan)
    groups: dict[str, dict[str, list]] = {s: dict(x=[], y=[], z=[], text=[]) for s in ("ok", "warn", "fail")}
    marks: dict[str, dict[str, list]] = {s: dict(x=[], y=[], z=[], text=[]) for s in ("warn", "fail")}
    for c in plan.columns:
        lean = c.min_lean_deg if c.lean_deg else _column_min_lean(c, p.lean_dz_mm(dz, "pillar"))
        pts = list(c.centers)
        sts = [column_status(c, k, flag_idx) for (k, _, _) in pts]
        i = 1
        while i < len(pts):                      # runs of steps with the same status, one polyline each
            j = i
            while j + 1 < len(pts) and sts[j + 1] == sts[i]:
                j += 1
            g = groups[sts[i]]
            for (k, x, y), s in zip(pts[i - 1:j + 1], sts[i - 1:j + 1]):
                g["x"].append(x); g["y"].append(y); g["z"].append(k * dz)
                g["text"].append(f"{c.id} k={k} {s.upper()} · min lean {lean:.1f}°")
            g["x"].append(None); g["y"].append(None); g["z"].append(None); g["text"].append("")
            i = j + 1
        for (k, x, y), s in zip(pts, sts):
            if s in marks:
                m = marks[s]
                m["x"].append(x); m["y"].append(y); m["z"].append(k * dz)
                m["text"].append(f"{c.id} k={k} {s.upper()}")
        xs_all += [x for (_, x, _) in pts]
        ys_all += [y for (_, _, y) in pts]
        zs_all += [k * dz for (k, _, _) in pts]
    labels = {"ok": "column ok", "warn": "column, WARN layers", "fail": "column, FAIL layers"}
    for st, g in groups.items():
        if g["x"]:
            traces.append(go.Scatter3d(x=g["x"], y=g["y"], z=g["z"], mode="lines", name=labels[st],
                                       line=dict(color=STATUS_COLOR[st], width=4), text=g["text"],
                                       hoverinfo="text"))
    for st, m in marks.items():
        if m["x"]:
            traces.append(go.Scatter3d(x=m["x"], y=m["y"], z=m["z"], mode="markers", showlegend=False,
                                       marker=dict(color=STATUS_COLOR[st], size=2), text=m["text"],
                                       hoverinfo="text"))

    # ---- paths grouped by kind, and by the status of their layer (failing layers in red / amber)
    sev_k = layer_severity_map(failure_ranges, layer_status)
    by_kind: dict[tuple[str, str], dict[str, list]] = {}
    n_paths = len(plan.paths)
    stride = max(1, int(np.ceil(n_paths / max_paths))) if n_paths > max_paths else 1
    seen: dict[str, int] = {}
    for pf in plan.paths:
        sev = sev_k.get(pf.k, "ok")
        i = seen.get(sev, 0)                              # the stride counts within each status group
        seen[sev] = i + 1
        if i % stride:
            continue
        pts = path_polyline(pf)
        if pts.shape[0] < 2:
            continue
        z = (plan.layers[pf.k].z_mm if pf.k < len(plan.layers) else pf.k * dz)
        g = by_kind.setdefault((pf.kind, sev), dict(x=[], y=[], z=[]))
        g["x"] += pts[:, 0].tolist() + [None]
        g["y"] += pts[:, 1].tolist() + [None]
        g["z"] += [z] * pts.shape[0] + [None]
        xs_all += [float(pts[:, 0].min()), float(pts[:, 0].max())]
        ys_all += [float(pts[:, 1].min()), float(pts[:, 1].max())]
        zs_all.append(z)
    for (kind, sev), g in sorted(by_kind.items(), key=lambda kv: (kv[0][1] != "ok", kv[0])):
        name = f"{kind} polyline" if sev == "ok" else f"{kind} in {sev.upper()} layers"
        traces.append(go.Scatter3d(x=g["x"], y=g["y"], z=g["z"], mode="lines",
                                   name=name + (f" (1 in {stride} shown)" if stride > 1 else ""),
                                   line=dict(color=PATH_COLOR.get(kind, TEXT) if sev == "ok" else STATUS_COLOR[sev],
                                             width=3 if sev == "ok" else 4), hoverinfo="skip"))

    # ---- calibration box at z=0
    if plan.cal_box_mm and (not xs_all or (max(xs_all) - min(xs_all)) > plan.cal_box_mm * 0.25):
        h = plan.cal_box_mm / 2.0
        traces.append(go.Scatter3d(x=[-h, h, h, -h, -h], y=[-h, -h, h, h, -h], z=[0] * 5, mode="lines",
                                   name=f"cal box {plan.cal_box_mm:g} mm", line=dict(color="#6e7681", width=2, dash="dash"),
                                   hoverinfo="skip"))
        xs_all += [-h, h]; ys_all += [-h, h]

    # ---- failing layers: the layer-status ruler beside the plan (v0.3)
    if failure_ranges:
        if xs_all:
            bx = (min(xs_all), max(xs_all), min(ys_all), max(ys_all))
        else:
            from .frames import plan_bounds
            bx = plan_bounds(plan)
        pad = 0.08 * max(bx[1] - bx[0], bx[3] - bx[2], 1e-3)
        z_top = max([plan.n_layers * dz] + [(r.k1 + 1) * dz for r in failure_ranges])
        traces += _ruler_traces(failure_ranges, dz, bx[1] + pad, bx[2] - pad, z_top)
        xs_all += [bx[0], bx[1] + pad]; ys_all += [bx[2] - pad, bx[3]]
        zs_all.append(z_top)

    fig = go.Figure(data=traces)
    if xs_all:
        zmax = max(zs_all) if zs_all else 0.0
        ranges = [(min(xs_all), max(xs_all)), (min(ys_all), max(ys_all)), (0.0, max(zmax, 1e-3))]
    else:
        ranges = [(0.0, 1.0)] * 3
    ttl = title or f"{plan.name} — {len(plan.columns)} columns, {n_paths} paths, {plan.n_layers} layers"
    fig.update_layout(**_layout(ttl, _scene(ranges, z_title=f"z (mm) = k × {p.layer_height_um:g} µm")))
    return fig


def _column_min_lean(c, dz: float) -> float:
    """Fallback when rules.check_columns has not populated lean_deg."""
    from ..rules.constraints import lean_angle_deg
    best = 90.0
    for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:]):
        best = min(best, lean_angle_deg(x1 - x0, y1 - y0, (k1 - k0) * dz))
    return best


__all__ = ["mesh_figure", "plan_figure_3d", "cluster_decimate", "layer_severity_map"]
