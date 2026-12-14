"""
ajslice.render.scene_json — a sliced plan as a render scene (JSON-able dict, µm). No bpy.

Purpose:     `plan_to_scene(plan_or_result, summary=None)` turns a `BuildPlan` (or a `pipeline.SliceResult`) into
             the scene the Blender build script draws: per layer k its slice z, its printability status (from
             `SliceResult.layer_status()`), the pillar Arcs exactly as the .lsp commands them (centre, ArcR,
             start / end angle) and every LWPOLYLINE with its bulges expanded to points; the bead size; the
             scaled mesh for an optional ghost.  The JSON is the only thing `blender_build.py` reads.
Inputs:      a BuildPlan / SliceResult (in mm, as the pipeline makes them).
Outputs:     a dict (`SCENE_FORMAT`, version `SCENE_VERSION`), µm everywhere; `write_scene()` / `load_scene()`.
Assumptions: the bead (one deposited line) is drawn as an ellipse, droplet wide and one layer tall, centred on
             the layer's slice plane — `[ASSUMED]` bead aspect (ours, no measurement); the layer height is the
             user's estimate `[ASSUMED]`.  No physics: the render shows the PLANNED deposit, not a print.
Shared:      this module is also loaded BY FILE PATH from inside Blender (`blender_build.py`), whose Python has
             numpy but neither trimesh nor shapely nor the ajslice package.  Keep the import-time dependencies
             to the standard library; numpy and ajslice are imported inside the functions that need them.
Tags:        battery-printing, tool, ajslice
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

SCENE_FORMAT = "ajslice-render-scene"
SCENE_VERSION = 2           # v2 (2026-10-24, user/process answers): line_width_um for path beads, pillar layer = disc
# v1.6 (process rule: "Yes, draw as printed"): each arc also carries "rp", the radius the drop PRINTS (M1:
# stroke / 2 + ArcR − droplet / 2, `model.printed_arc_radius_mm`); a figure draws the disc at rp, "r" stays the Arc's
# own radius (the toolpath).  Optional, so a version-2 scene without it still loads (drawn at r).
STATUS_VALUES = ("ok", "warn", "fail")          # what the render colours ("info" is drawn as ok)
SEVERITY_VALUES = ("ok", "info", "warn", "fail")  # progress.LayerStatus.severity
RING_SEGMENTS = 24          # segments per pillar Arc = preview.buildup.RING_SEGMENTS (the app's view; display only)
COORD_DECIMALS = 3          # µm → 1 nm; far below the bead size and below float32 STL resolution
EXPLAIN_MAX_LAYERS = 2000   # explain_layer() is called for at most this many flagged layers (FAIL first)
SPOT_MAX_POINTS = 96        # overhang-spot outlines are simplified to about this many points (display only)
BEAD_NOTE = ("path bead = one continuous trace drawn as an ellipse line_width_um wide (process rule: one trace "
             "makes a 50-60 um wall; preset 55 um = midpoint [ASSUMED]) and one layer tall (height_um = the "
             "layer-height estimate [ASSUMED]), centred on the slice plane; ellipse shape [ASSUMED] (ours); no flow, "
             "spreading, sagging or coalescence is modelled")
PILLAR_NOTE = ("pillar layer = a disc of outer diameter 2 x ArcR, one layer tall, at the Arc centre (process rule: "
               "printed pillar = 2R); the arcs keep the commanded Arc (centre, ArcR, start / end angle)")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _r(x: float, nd: int = COORD_DECIMALS) -> float:
    """Round to `nd` decimals as a plain float (JSON-safe; -0.0 → 0.0)."""
    v = round(float(x), nd)
    return 0.0 if v == 0 else v


def _xy_um(x_mm: float, y_mm: float) -> list[float]:
    return [_r(x_mm * 1000.0), _r(y_mm * 1000.0)]


def arc_points(cx: float, cy: float, r: float, a0_deg: float, a1_deg: float,
               n: int = 24) -> list[tuple[float, float]]:
    """n + 1 points of the Arc from a0 to a1 (degrees, counter-clockwise), n equal segments.  The same formula as
    `preview.buildup.ring_points` (the app's 3D build-up view), so the render and the app draw identical rings
    (numpy-free here: Blender loads this module by path).  Both ends included."""
    a0, sweep = math.radians(float(a0_deg)), math.radians(float(a1_deg) - float(a0_deg))
    n = max(1, int(n))
    return [(cx + r * math.cos(a0 + sweep * t / n), cy + r * math.sin(a0 + sweep * t / n)) for t in range(n + 1)]


def path_points_mm(pf) -> list[tuple[float, float]]:
    """A PathFeature's points with the bulges expanded by `preview.frames.path_polyline` — the function the
    app's 3D build-up view uses (12 points per 90° of arc), so both views draw the same polyline.  A closed path
    does not repeat its first point (the render closes the curve itself)."""
    from ..preview.frames import path_polyline
    pts = [(float(x), float(y)) for x, y in path_polyline(pf)]
    if pf.closed and len(pts) > 2 and pts[0] == pts[-1]:
        pts.pop()
    return pts


def _status_of(severity: str) -> str:
    return "ok" if severity in ("ok", "info") else severity


# --------------------------------------------------------------------------- #
# layer status: from SliceResult.layer_status() whenever there is one
# --------------------------------------------------------------------------- #
def _status_from_flags(plan, n_layers: int) -> list[dict]:
    """Parametric plans (no slice layers, no SliceResult): worst WARN / FAIL flag per k, with the same ignored
    bookkeeping codes as `SliceResult.layer_status()` (LAYER, CLASSIFY; flags without k are plan-wide)."""
    from ..model import Severity
    try:
        from ..pipeline import STATUS_IGNORED_CODES
    except Exception:                                             # pragma: no cover - pipeline always importable
        STATUS_IGNORED_CODES = ("LAYER", "CLASSIFY")
    rank = {Severity.INFO: 1, Severity.WARN: 2, Severity.FAIL: 3}
    names = {0: "ok", 1: "info", 2: "warn", 3: "fail"}
    worst = [0] * n_layers
    codes: list[dict[str, int]] = [dict() for _ in range(n_layers)]
    for f in plan.flags:
        if f.code in STATUS_IGNORED_CODES or f.k is None or not 0 <= int(f.k) < n_layers:
            continue
        k, r = int(f.k), rank[f.severity]
        worst[k] = max(worst[k], r)
        if r >= 2:
            codes[k][f.code] = max(codes[k].get(f.code, 0), r)
    return [{"severity": names[worst[k]],
             "codes": [c for c, _ in sorted(codes[k].items(), key=lambda t: (-t[1], t[0]))]}
            for k in range(n_layers)]


def _layer_statuses(plan, result, layer_status) -> tuple[list[dict], str]:
    """[{severity, codes}] per layer index and a one-line description of where it came from."""
    n = plan.n_layers
    if layer_status is None and result is not None and hasattr(result, "layer_status"):
        layer_status = result.layer_status()
        src = "SliceResult.layer_status() (flags + mesh OVERHANG spread over the layers its faces span)"
    elif layer_status is not None:
        src = "layer_status given by the caller"
    elif plan.layers:
        from ..pipeline import SliceResult
        layer_status = SliceResult(plan=plan, mesh=None).layer_status()
        src = "SliceResult(plan, mesh=None).layer_status() — the plan's flags only (no mesh OVERHANG)"
    else:
        return _status_from_flags(plan, n), "plan flags per layer (parametric plan: no slice layers)"
    by_k = {int(s.k): s for s in layer_status}
    out = []
    for k in range(n):
        s = by_k.get(k)
        out.append({"severity": s.severity if s is not None else "ok",
                    "codes": list(s.codes) if s is not None else []})
    return out, src


# --------------------------------------------------------------------------- #
# explanations (v0.4 contract, ajslice/explain.py) — optional, guarded
# --------------------------------------------------------------------------- #
def _geom_outline_um(geom, max_points: int = SPOT_MAX_POINTS) -> Optional[list[list[float]]]:
    """Exterior ring of the largest polygon part of a shapely geometry, in µm, simplified for display."""
    if geom is None:
        return None
    try:
        parts = list(getattr(geom, "geoms", [geom]))
        polys = [g for g in parts if getattr(g, "geom_type", "") == "Polygon" and not g.is_empty]
        if not polys:
            return None
        g = max(polys, key=lambda p: p.area)
        ring = list(g.exterior.coords)
        if len(ring) > max_points:
            tol = g.exterior.length / max_points / 4.0
            ring = list(g.exterior.simplify(tol, preserve_topology=False).coords)
        if len(ring) > 1 and ring[0] == ring[-1]:
            ring = ring[:-1]
        return [_xy_um(x, y) for x, y in ring]
    except Exception:
        return None


def explain_entry(ex) -> dict:
    """One `explain.LayerExplain` → the JSON block stored on its layer (µm)."""
    def num(v, nd: int = COORD_DECIMALS):
        v = float(v)
        return _r(v, nd) if math.isfinite(v) else None             # JSON has no Infinity: None = "nothing below"

    spots = []
    for s in getattr(ex, "spots", []) or []:
        spots.append({"xy_um": _xy_um(*s.xy_mm), "protrusion_um": num(s.protrusion_um),
                      "beyond_allowed_um": num(s.beyond_allowed_um), "slope_deg": num(s.slope_deg, 2),
                      "edge_len_um": num(s.edge_len_um), "area_um2": num(s.area_um2),
                      "floating": not math.isfinite(float(s.protrusion_um)),
                      "outline_um": _geom_outline_um(getattr(s, "polygon", None))})
    return {"severity": str(ex.severity), "codes": list(ex.codes), "text": str(ex.text or ""),
            "other": [str(x) for x in (ex.other or [])], "allowed_step_um": num(ex.allowed_step_um),
            "layer_height_um": num(ex.layer_height_um),
            "overhang_edge_fraction": num(ex.overhang_edge_fraction, 6), "spots": spots}


def _explanations(result, statuses: list[dict], max_layers: int) -> tuple[dict[int, dict], list[str]]:
    """{k: explain block} for flagged layers (FAIL first, then WARN, low k first), when the result has
    `explain_layer` (module, v0.4).  Errors are reported, never fatal."""
    out: dict[int, dict] = {}
    notes: list[str] = []
    if result is None or not hasattr(result, "explain_layer"):
        return out, ["no explanations: this SliceResult has no explain_layer() (pre-v0.4 pipeline)"]
    order = ([k for k, s in enumerate(statuses) if s["severity"] == "fail"]
             + [k for k, s in enumerate(statuses) if s["severity"] == "warn"])
    if len(order) > max_layers:
        notes.append(f"explanations for the first {max_layers} of {len(order)} flagged layers only")
        order = order[:max_layers]
    n_err = 0
    for k in sorted(order):
        try:
            out[k] = explain_entry(result.explain_layer(k))
        except Exception as exc:                                   # one bad layer must not stop the export
            n_err += 1
            if n_err <= 3:
                notes.append(f"explain_layer({k}) failed: {exc.__class__.__name__}: {exc}")
    if n_err > 3:
        notes.append(f"explain_layer failed on {n_err} layers in all")
    return out, notes


# --------------------------------------------------------------------------- #
# the scene
# --------------------------------------------------------------------------- #
_SUMMARY_KEYS = ("name", "source_stl", "scale_note", "layers", "columns", "paths", "predicted_features",
                 "layer_status_counts", "failure_ranges", "flag_counts", "subtrace_area_fraction",
                 "dropped_subtrace", "notes", "print_time")


def _summary_excerpt(summary: Optional[dict]) -> Optional[dict]:
    if not summary:
        return None
    ex = {k: summary[k] for k in _SUMMARY_KEYS if k in summary}
    oh = summary.get("overhang")
    if isinstance(oh, dict):
        ex["overhang"] = {k: oh.get(k) for k in ("verdict", "summary", "fraction_below", "critical_deg")}
    sup = summary.get("support")
    if isinstance(sup, dict):
        ex["support"] = {k: sup[k] for k in ("worst_step_um", "basis", "n_fail", "n_warn") if k in sup}
    return json.loads(json.dumps(ex, default=str))                 # plain JSON types only


def plan_to_scene(plan, summary: Optional[dict] = None, *, layer_status=None, ghost: Optional[dict] = None,
                  scale: Optional[dict] = None, explain: bool = True,
                  max_explain_layers: int = EXPLAIN_MAX_LAYERS) -> dict:
    """BuildPlan or SliceResult → render scene dict (µm, JSON-able).

    plan:         a `BuildPlan`, or a `pipeline.SliceResult` (then its `layer_status()` gives the status, its
                  `summary()` the excerpt when `summary` is None, and its `explain_layer(k)` — when present —
                  the per-layer explanations).
    summary:      `SliceResult.summary()` (optional; only an excerpt is stored).
    layer_status: list[progress.LayerStatus] to use instead (must agree with the plan's layers).
    ghost:        {"stl": <path relative to the scene file>, "units": "mm", ...} of the scaled mesh (optional).
    scale:        {"factor": f, ...} — the uniform scale relative to the mesh as loaded (optional).

    Per layer: k, z_um (the slice plane; parametric plans: (k + ½)·dz), status ok / warn / fail ("info" folded
    into ok) + the raw severity and codes, arcs [{id, c, r, a0, a1}] (degrees, a0 = k·rotation mod 360,
    a1 = a0 + sweep, r = the ArcR the .lsp draws), paths [{id, kind, closed, pts}] (bulges expanded by
    preview.frames.path_polyline, as the app's 3D build-up view)."""
    from ..lisp.emit import arc_radius_mm
    result = None
    if hasattr(plan, "plan") and hasattr(plan, "layer_status"):
        result, plan = plan, plan.plan
        if summary is None:
            try:
                summary = result.summary()
            except Exception:
                summary = None
    p = plan.profile
    n = plan.n_layers
    dz_um = float(p.layer_height_um)
    statuses, status_src = _layer_statuses(plan, result, layer_status)
    zs = ([float(L.z_mm) * 1000.0 for L in plan.layers] if plan.layers and len(plan.layers) == n
          else [(k + 0.5) * dz_um for k in range(n)])
    layers = [{"k": k, "z_um": _r(zs[k]), "status": _status_of(statuses[k]["severity"]),
               "severity": statuses[k]["severity"], "codes": statuses[k]["codes"], "arcs": [], "paths": []}
              for k in range(n)]
    rot, sweep = float(p.arc_rotation_deg), float(p.arc_sweep_deg)
    from ..model import printed_arc_radius_mm
    d_mm, stroke_mm = float(p.droplet_mm), float(p.arc_stroke_mm)

    def _rp(r_um_: float) -> float:                  # v1.6: the disc the drop prints (process rule, draw as printed)
        return printed_arc_radius_mm(r_um_ / 1000.0, d_mm, stroke_mm) * 1000.0
    for col in plan.columns:
        r_um = arc_radius_mm(plan, col) * 1000.0
        for (k, x, y) in col.centers:
            if not 0 <= k < n:
                continue
            if getattr(col, "radii", None):            # v1.6 (work-package): the column's ArcR on this layer
                r_um = arc_radius_mm(plan, col, None, k) * 1000.0
            a0 = (k * rot) % 360.0
            # v0.7: one arc per PRINTED drop (growth matching: extra drops at the same centre, left-out drops none)
            for _ in range(max(0, 1 + int(col.extra_drops.get(k, 0)))):
                layers[k]["arcs"].append({"id": col.id, "c": _xy_um(x, y), "r": _r(r_um), "rp": _r(_rp(r_um)),
                                          "a0": _r(a0, 6),
                                          "a1": _r(a0 + sweep, 6)})
    seq: dict[int, int] = {}
    for pf in plan.paths:
        if not 0 <= pf.k < n:
            continue
        pts = path_points_mm(pf)
        i = seq.get(pf.k, 0)
        seq[pf.k] = i + 1
        layers[pf.k]["paths"].append({"id": pf.id or f"S{pf.k}_{i}", "kind": str(pf.kind), "closed": bool(pf.closed),
                                      "pts": [_xy_um(x, y) for x, y in pts]})
    notes: list[str] = []
    if explain and result is not None:
        ex, ex_notes = _explanations(result, statuses, max_explain_layers)
        notes += ex_notes
        for k, block in ex.items():
            layers[k]["explain"] = block
    counts = {s: 0 for s in SEVERITY_VALUES}
    for st in statuses:
        counts[st["severity"]] = counts.get(st["severity"], 0) + 1
    bead_r = float(p.droplet_um) / 2.0
    lw_um = float(p.line_width_mm) * 1000.0 if hasattr(p, "line_width_mm") else 2.0 * bead_r
    scene = {
        "format": SCENE_FORMAT, "version": SCENE_VERSION, "units": "um",
        "name": plan.name, "source_stl": plan.source_stl, "scale_note": plan.scale_note or "",
        "scale": dict(scale) if scale else None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": {"tool": "ajslice", "version": _ajslice_version(), "module": "ajslice.render.scene_json"},
        "profile": {"nozzle_um": p.nozzle_um, "droplet_um": float(p.droplet_um),
                    "layer_height_um": dz_um, "layer_height_note": "[ASSUMED] user estimate",
                    "critical_angle_deg": float(p.critical_angle_deg), "min_trace_um": float(p.min_trace_um),
                    "line_width_um": _r(lw_um),
                    "line_width_note": (p.preset_notes.get("line_width_um") if getattr(p, "line_width_um", None)
                                        and "line_width_um" not in p.user_supplied else
                                        ("user-supplied" if "line_width_um" in getattr(p, "user_supplied", ())
                                         else "[ASSUMED] default 55/30 x droplet")),
                    "arc_sweep_deg": sweep, "arc_rotation_deg": rot, "passes": int(max(1, plan.passes))},
        "line_width_um": _r(lw_um),
        "bead": {"radius_um": _r(bead_r), "radius_note": "droplet / 2 (the droplet, not the drawn trace: see line_width_um)",
                 "height_um": _r(dz_um), "shape": "ellipse", "note": BEAD_NOTE},
        "pillar": {"model": "disc", "outer_diameter": "2 x ArcR", "height_um": _r(dz_um), "note": PILLAR_NOTE},
        "ring_segments": _app_ring_segments(),
        "geometry_note": ("xy identical to the app's 3D build-up view (preview.buildup): paths from "
                          "frames.path_polyline, arcs sampled like buildup.ring_points with ring_segments; z_um = the "
                          "slice plane = bead centre (the app draws its lines at the slab bottom, k x layer height)"),
        "status_source": status_src,
        "status_counts": counts,
        "n_layers": n, "n_arcs": sum(len(L["arcs"]) for L in layers),
        "n_paths": sum(len(L["paths"]) for L in layers),
        "n_path_points": sum(len(P["pts"]) for L in layers for P in L["paths"]),
        "ghost": dict(ghost) if ghost else None,
        "summary": _summary_excerpt(summary),
        "notes": notes,
        "layers": layers,
    }
    lo, hi = scene_bounds(scene)
    scene["deposit_bounds_um"] = None if lo is None else {"min": [_r(v) for v in lo], "max": [_r(v) for v in hi]}
    return scene


def _app_ring_segments() -> int:
    """The app's ring sampling (preview.buildup.RING_SEGMENTS) at export time, so both views stay identical."""
    try:
        from ..preview.buildup import RING_SEGMENTS as n
        return int(n)
    except Exception:                                             # plotly missing etc.: the same default
        return RING_SEGMENTS


def _ajslice_version() -> str:
    try:
        from .. import __version__
        return str(__version__)
    except Exception:
        return "?"


# --------------------------------------------------------------------------- #
# file I/O
# --------------------------------------------------------------------------- #
def write_scene(scene: dict, path) -> Path:
    """Write the scene as compact UTF-8 JSON (one layer per line, so diffs and `head` stay readable)."""
    path = Path(path)
    head = {k: v for k, v in scene.items() if k != "layers"}
    lines = [json.dumps(L, separators=(",", ":"), ensure_ascii=False) for L in scene.get("layers", [])]
    body = json.dumps(head, indent=1, ensure_ascii=False)
    text = body[:-1].rstrip() + ',\n "layers": [\n' + ",\n".join(lines) + "\n ]\n}\n"
    json.loads(text)                                               # never write a file we cannot read back
    path.write_text(text, encoding="utf-8")
    return path


def load_scene(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# validation (used by tests and by blender_build.py --check-only)
# --------------------------------------------------------------------------- #
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_xy(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(t) for t in v)


def validate_scene(scene: Any, scene_dir=None, max_problems: int = 30) -> list[str]:
    """Problems with a scene dict (empty list = OK).  With `scene_dir`, a ghost STL must exist next to it."""
    P: list[str] = []

    def bad(msg: str) -> bool:
        P.append(msg)
        return len(P) >= max_problems

    if not isinstance(scene, dict):
        return ["scene is not a JSON object"]
    if scene.get("format") != SCENE_FORMAT:
        bad(f"format is {scene.get('format')!r}, expected {SCENE_FORMAT!r}")
    if scene.get("version") != SCENE_VERSION:
        bad(f"version is {scene.get('version')!r}, this script reads version {SCENE_VERSION}")
    if scene.get("units") != "um":
        bad(f"units is {scene.get('units')!r}, expected 'um'")
    bead = scene.get("bead") or {}
    for key in ("radius_um", "height_um"):
        if not (_is_num(bead.get(key)) and bead.get(key) > 0):
            bad(f"bead.{key} must be a number > 0 (got {bead.get(key)!r})")
    if not (_is_num(scene.get("line_width_um")) and scene.get("line_width_um") > 0):
        bad(f"line_width_um must be a number > 0 (got {scene.get('line_width_um')!r})")
    rs = scene.get("ring_segments", RING_SEGMENTS)
    if not (isinstance(rs, int) and not isinstance(rs, bool) and rs >= 3):
        bad(f"ring_segments must be an integer >= 3 (got {rs!r})")
    layers = scene.get("layers")
    if not isinstance(layers, list) or not layers:
        bad("layers must be a non-empty list")
        return P
    if scene.get("n_layers") is not None and scene.get("n_layers") != len(layers):
        bad(f"n_layers = {scene.get('n_layers')} but {len(layers)} layers are listed")
    z_prev = -math.inf
    n_dep = 0
    for i, L in enumerate(layers):
        if not isinstance(L, dict):
            if bad(f"layer {i} is not an object"):
                return P
            continue
        if L.get("k") != i:
            if bad(f"layer {i}: k = {L.get('k')!r} (layers must be listed k = 0, 1, 2, … without gaps)"):
                return P
        z = L.get("z_um")
        if not _is_num(z):
            if bad(f"layer {i}: z_um is not a number"):
                return P
        elif z <= z_prev:
            if bad(f"layer {i}: z_um {z} does not increase (previous {z_prev})"):
                return P
        else:
            z_prev = z
        if L.get("status") not in STATUS_VALUES:
            if bad(f"layer {i}: status {L.get('status')!r} not in {STATUS_VALUES}"):
                return P
        if L.get("severity", "ok") not in SEVERITY_VALUES:
            if bad(f"layer {i}: severity {L.get('severity')!r} not in {SEVERITY_VALUES}"):
                return P
        for a in L.get("arcs", []):
            n_dep += 1
            ok = (isinstance(a, dict) and _is_xy(a.get("c")) and _is_num(a.get("r")) and a.get("r") > 0
                  and _is_num(a.get("a0")) and _is_num(a.get("a1")) and a.get("a1") > a.get("a0"))
            if not ok and bad(f"layer {i}: bad arc {str(a)[:80]} (needs c [x, y], r > 0, a1 > a0)"):
                return P
        for pth in L.get("paths", []):
            n_dep += 1
            pts = pth.get("pts") if isinstance(pth, dict) else None
            if not (isinstance(pts, list) and len(pts) >= 1 and all(_is_xy(q) for q in pts)):
                if bad(f"layer {i}: path {str(pth)[:60]} has no valid pts [[x, y], …]"):
                    return P
    if n_dep == 0:
        bad("the scene has no deposits (no arcs and no paths on any layer)")
    g = scene.get("ghost")
    if g:
        if not isinstance(g, dict) or not g.get("stl"):
            bad("ghost must be {stl: <path>, units: 'mm'|'um', …} or null")
        elif g.get("units") not in ("mm", "um"):
            bad(f"ghost.units is {g.get('units')!r}, expected 'mm' or 'um'")
        elif scene_dir is not None and not (Path(scene_dir) / g["stl"]).is_file():
            bad(f"ghost STL {g['stl']} not found next to the scene ({scene_dir})")
    return P


# --------------------------------------------------------------------------- #
# geometry helpers shared with blender_build.py (pure Python / numpy)
# --------------------------------------------------------------------------- #
def scene_bounds(scene: dict) -> tuple[Optional[list[float]], Optional[list[float]]]:
    """Axis-aligned box of every deposit in µm, bead size included: ([x0, y0, z0], [x1, y1, z1])."""
    bead = scene.get("bead") or {}
    hb = float(bead.get("height_um", 0.0))
    rb = float(scene.get("line_width_um") or 2.0 * float(bead.get("radius_um", 0.0))) / 2.0   # path half-width
    x0 = y0 = z0 = math.inf
    x1 = y1 = z1 = -math.inf
    for L in scene.get("layers", []):
        z = float(L["z_um"])
        had = False
        for a in L.get("arcs", []):
            (cx, cy), r = a["c"], float(a.get("rp") or a["r"])     # pillar layer = the disc it prints (v1.6; was ArcR)
            x0, x1, y0, y1 = min(x0, cx - r), max(x1, cx + r), min(y0, cy - r), max(y1, cy + r)
            had = True
        for pth in L.get("paths", []):
            for x, y in pth["pts"]:
                x0, x1, y0, y1 = min(x0, x - rb), max(x1, x + rb), min(y0, y - rb), max(y1, y + rb)
                had = True
        if had:
            z0, z1 = min(z0, z - hb / 2.0), max(z1, z + hb / 2.0)
    if not math.isfinite(x0):
        return None, None
    return [x0, y0, z0], [x1, y1, z1]


def frame_layers(n_layers: int, n_frames: int) -> list[int]:
    """Top layer index shown on each animation frame: non-decreasing, first frame k = 0, last frame k = n−1,
    as evenly spaced as the frame count allows.  `n_frames` is capped at `n_layers` (one frame per layer)."""
    if n_layers <= 0 or n_frames <= 0:
        return []
    m = min(int(n_frames), int(n_layers))
    if m == 1:
        return [n_layers - 1]
    return [int(round(i * (n_layers - 1) / (m - 1))) for i in range(m)]


def nice_length(x: float) -> float:
    """Largest 1 / 2 / 5 × 10ⁿ not above x (x > 0) — scale-bar lengths."""
    if not x > 0:
        raise ValueError("nice_length needs x > 0")
    e = math.floor(math.log10(x))
    for m in (5.0, 2.0, 1.0):
        v = m * 10.0 ** e
        if v <= x * (1 + 1e-12):
            return v
    return 10.0 ** e


def view_direction(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """Unit vector from the target TO the camera (azimuth from +X counter-clockwise, elevation above XY)."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def camera_basis(direction: Sequence[float]) -> tuple[tuple, tuple, tuple]:
    """(right, up, back) unit vectors of a camera looking along −direction with world +Z up."""
    bx, by, bz = direction
    n = math.sqrt(bx * bx + by * by + bz * bz)
    back = (bx / n, by / n, bz / n)
    rx, ry, rz = -back[1], back[0], 0.0                            # right = Z × back, normalised
    rn = math.hypot(rx, ry)
    if rn < 1e-9:                                                  # looking straight down
        right = (1.0, 0.0, 0.0)
    else:
        right = (rx / rn, ry / rn, rz)
    up = (back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2],
          back[0] * right[1] - back[1] * right[0])
    return right, up, back


def project(points: Iterable[Sequence[float]], direction: Sequence[float]) -> list[tuple[float, float]]:
    """Orthographic image-plane coordinates (right, up) of 3D points for a camera along −direction."""
    right, up, _ = camera_basis(direction)
    return [(p[0] * right[0] + p[1] * right[1] + p[2] * right[2], p[0] * up[0] + p[1] * up[1] + p[2] * up[2])
            for p in points]


def box_corners(lo: Sequence[float], hi: Sequence[float]) -> list[tuple[float, float, float]]:
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def ortho_framing(lo: Sequence[float], hi: Sequence[float], azimuth_deg: float, elevation_deg: float,
                  aspect: float, margin: float = 0.08, extra: Iterable[Sequence[float]] = (),
                  pad_px_frac: tuple = (0.0, 0.0, 0.0, 0.0)) -> dict:
    """Orthographic camera that shows the box lo–hi (and the `extra` points) inside the frame.

    aspect = image height / width.  margin = free fraction of the frame on each side.  pad_px_frac =
    (left, right, bottom, top) extra fractions of the frame kept free for overlays (title, legend).
    Returns {target, direction, ortho_scale (frame WIDTH in scene units), centre_uv, half_w, half_h}; the
    caller places the camera at target + direction × distance."""
    pts = box_corners(lo, hi) + [tuple(p) for p in extra]
    d = view_direction(azimuth_deg, elevation_deg)
    uv = project(pts, d)
    u0, u1 = min(u for u, _ in uv), max(u for u, _ in uv)
    v0, v1 = min(v for _, v in uv), max(v for _, v in uv)
    pl, pr, pb, pt = pad_px_frac
    avail_w = 1.0 - 2.0 * margin - pl - pr
    avail_h = 1.0 - 2.0 * margin - pb - pt
    if avail_w <= 0.1 or avail_h <= 0.1:
        raise ValueError("margins / overlay pads leave no room for the scene")
    width = max((u1 - u0) / avail_w, (v1 - v0) / (avail_h * aspect), 1e-9)
    height = width * aspect
    # centre of the free area, expressed as an offset of the box centre in the image plane
    cu = (u0 + u1) / 2.0 - width * (pl - pr) / 2.0
    cv = (v0 + v1) / 2.0 - height * (pb - pt) / 2.0
    right, up, _ = camera_basis(d)
    # target = a 3D point whose projection is (cu, cv): start at the box centre, shift in the image plane
    c = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
    cu0, cv0 = project([c], d)[0]
    du, dv = cu - cu0, cv - cv0
    target = tuple(c[i] + du * right[i] + dv * up[i] for i in range(3))
    return {"target": target, "direction": d, "ortho_scale": width, "half_w": width / 2.0,
            "half_h": height / 2.0, "centre_uv": (cu, cv)}


def in_frame(points: Iterable[Sequence[float]], framing: dict, tol: float = 1e-9) -> bool:
    """True when every point projects inside the framing's image rectangle."""
    cu, cv = framing["centre_uv"]
    hw, hh = framing["half_w"], framing["half_h"]
    return all(abs(u - cu) <= hw * (1 + tol) and abs(v - cv) <= hh * (1 + tol)
               for u, v in project(points, framing["direction"]))


# viridis anchor colours (matplotlib, sRGB) at 0, 0.25, 0.5, 0.75, 1 — ordered variables (figures.md)
VIRIDIS = ((0.0, (0.267, 0.005, 0.329)), (0.25, (0.229, 0.322, 0.545)), (0.5, (0.128, 0.567, 0.551)),
           (0.75, (0.369, 0.789, 0.383)), (1.0, (0.993, 0.906, 0.144)))


def viridis(t: float) -> tuple[float, float, float]:
    """sRGB colour of t ∈ [0, 1] on viridis (piece-wise linear between 5 anchors, interpolated in sRGB)."""
    t = min(max(float(t), 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(VIRIDIS, VIRIDIS[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return tuple(c0[i] + f * (c1[i] - c0[i]) for i in range(3))
    return VIRIDIS[-1][1]


def simplify_polyline(pts, tol: float, closed: bool = False):
    """Douglas–Peucker simplification (numpy, iterative) — DISPLAY ONLY.  Keeps the end points (and, for a
    closed ring, the point farthest from the first one).  Returns an (m, 2) array."""
    import numpy as np
    P = np.asarray(pts, dtype=float).reshape(-1, 2)
    if tol <= 0 or len(P) <= 3:
        return P
    if closed:
        far = int(np.argmax(((P - P[0]) ** 2).sum(axis=1)))
        if far == 0:
            return P[:1]
        a = simplify_polyline(P[:far + 1], tol)
        b = simplify_polyline(np.vstack([P[far:], P[:1]]), tol)
        return np.vstack([a, b[1:-1]])
    keep = np.zeros(len(P), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        ab = b - a
        L2 = float(ab @ ab)
        seg = P[i + 1:j]
        if L2 < 1e-24:
            dist = np.sqrt(((seg - a) ** 2).sum(axis=1))
        else:
            t = np.clip(((seg - a) @ ab) / L2, 0.0, 1.0)
            dist = np.sqrt(((seg - (a + t[:, None] * ab)) ** 2).sum(axis=1))
        m = int(np.argmax(dist))
        if dist[m] > tol:
            keep[i + 1 + m] = True
            stack += [(i, i + 1 + m), (i + 1 + m, j)]
    return P[keep]


PNG_NOTE_LIMIT = 511        # Blender 5.2.2 writes at most 511 characters of the stamp note into the PNG (measured)


def fit_note(info: dict, limit: int = 440, drop_order: Sequence[str] = ()) -> dict:
    """Provenance dict for the PNG 'Note' chunk: drop the keys in `drop_order` (first = least important) until
    its compact JSON is at most `limit` characters; long string values are cut to 60 characters first.  The
    default limit leaves room for the keys bpy_common adds itself (blender, bpy_common version)."""
    out = {k: (v[:57] + "..." if isinstance(v, str) and len(v) > 60 and k != "scene_sha256" else v)
           for k, v in info.items()}
    for key in list(drop_order):
        if len(json.dumps(out, ensure_ascii=True, separators=(",", ":"))) <= limit:
            break
        out.pop(key, None)
    return out


def read_binary_stl(path):
    """(vertices (V, 3) float32, faces (F, 3) int32) of a BINARY STL, vertices merged exactly.  numpy only
    (Blender's Python has no trimesh).  Raises ValueError for an ASCII or truncated file."""
    import numpy as np
    raw = Path(path).read_bytes()
    if len(raw) < 84:
        raise ValueError(f"{path}: too short for a binary STL")
    n = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0])
    if len(raw) != 84 + 50 * n:
        raise ValueError(f"{path}: not a binary STL ({len(raw)} bytes for {n} triangles; ASCII STL is not read)")
    rec = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    tri = np.frombuffer(raw, dtype=rec, count=n, offset=84)["v"].reshape(-1, 3)
    verts, inv = np.unique(tri, axis=0, return_inverse=True)
    return verts.astype(np.float32), inv.reshape(-1, 3).astype(np.int32)
