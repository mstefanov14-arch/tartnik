"""
A CONTRACT STUB of `ajslice.optimize.candidates` (builder B3) for the v1.0 GUI tests and the `--demo optimizer`
screenshots, used ONLY while the real module is not merged (builder B1).  It returns `contracts.Candidate`s built from
real geometry, so the sheet, the compare, the heatmap and *Use this design* run end to end:

  A "Solid prism (stub)"   — the part's top-view footprint extruded to the target height (vertical walls print);
  B "Convex hull (stub)"   — the scaled mesh's convex hull.

Each candidate is sliced with `pipeline.slice_mesh_obj` and scored with a coarse voxel IoU (ours, test only).  It is
NOT the optimizer: no redesign operator lives here.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ajslice.optimize.contracts import Candidate, Metrics, OpReport, SectionStack


def _scaled(mesh, target_height_mm: float, max_width_mm: float):
    m = mesh.copy()
    m.apply_translation(-m.bounds[0])
    ex = m.extents
    s = target_height_mm / ex[2] if ex[2] > 0 else 1.0
    # v1.4 (R12, 2026-11-08): None = no width limit, as the real optimize() takes it (the sheet's blank Max width)
    if max_width_mm is not None and max(ex[0], ex[1]) * s > max_width_mm:
        s *= max_width_mm / (max(ex[0], ex[1]) * s)
    m.apply_scale(s)
    c = (m.bounds[0] + m.bounds[1]) / 2.0
    m.apply_translation([-c[0], -c[1], -m.bounds[0][2]])
    return m, s


def _prism(mesh, h: float):
    import trimesh
    from shapely.ops import unary_union
    from shapely.geometry import Polygon
    tri = mesh.vertices[mesh.faces][:, :, :2]
    polys = [Polygon(t) for t in tri if Polygon(t).area > 1e-12]
    fp = unary_union(polys).buffer(0)
    if fp.geom_type == "MultiPolygon":
        fp = max(fp.geoms, key=lambda g: g.area)
    return trimesh.creation.extrude_polygon(fp.simplify(fp.length / 400.0), h)


def _iou(a, b, n: int = 24) -> float:
    lo = np.minimum(a.bounds[0], b.bounds[0])
    hi = np.maximum(a.bounds[1], b.bounds[1])
    g = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], n) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    try:
        ia, ib = a.contains(g), b.contains(g)
    except Exception:
        return 0.0
    u = (ia | ib).sum()
    return float((ia & ib).sum() / u) if u else 1.0


def _heat(orig, cand) -> np.ndarray:
    import trimesh
    try:
        _, d, _ = trimesh.proximity.closest_point(orig, cand.vertices)
        inside = orig.contains(cand.vertices)
        return np.where(inside, -d, d) * 1000.0
    except Exception:
        return np.zeros(len(cand.vertices))


def optimize(source, profile, *, intent="preserve", target_height_mm=0.5, max_width_mm=8.0, allow_removal=False,
             progress=None, cancel=None, name=None):
    from ajslice.pipeline import slice_mesh_obj
    from ajslice.ui import _helpers as H
    from ajslice.progress import Cancelled, ProgressEvent
    mesh = getattr(source, "mesh", source)
    orig, s = _scaled(mesh, float(target_height_mm), None if max_width_mm is None else float(max_width_mm))
    shapes = [("Solid prism (stub)", _prism(orig, float(target_height_mm)), "widen_below",
               "Overhangs filled straight down to the substrate (stub)"),
              ("Convex hull (stub)", orig.convex_hull, "lowpoly_rigid", "The body as its convex hull (stub)")]
    out = []
    base = H.safe_name(name or "", "Optimized")                  # <model>_optN, like candidates.optimize(name=…)
    for i, (name, cm, op, summary) in enumerate(shapes):
        if cancel is not None and cancel():
            raise Cancelled("optimizer cancelled")
        if progress is not None:
            progress(ProgressEvent(stage="slice", message=f"candidate {i + 1} of {len(shapes)}: {name}",
                                   fraction=(i + 0.5) / len(shapes)))
        res = slice_mesh_obj(cm, profile, name=f"{base}_opt{i + 1}", workers=1)
        st = H.layer_status_for(res)
        c = H.status_counts(st["statuses"])
        summ = res.summary()
        iou = _iou(orig, cm)
        stack = SectionStack(sections=[], z_mm=[], layer_height_mm=profile.layer_height_mm, name=name,
                             meta=dict(scale=s, intent=intent, stub=True))
        m = Metrics(volume_iou=iou, silhouette_iou={"top": min(1.0, iou + 0.1), "front": iou, "side": iou},
                    mean_dist_um=10.0 * (i + 1), max_dist_um=40.0 * (i + 1), volume_ratio=float(cm.volume / orig.volume)
                    if orig.volume else 1.0, added_mm3=max(0.0, float(cm.volume - orig.volume)),
                    removed_mm3=max(0.0, float(orig.volume - cm.volume)), elements={"bodies": (1, 1)},
                    fail_layers=int(c["fail"]), warn_layers=int(c["warn"]), features=res.plan.predicted_features(),
                    print_time_s=(summ.get("print_time") or {}).get("total_seconds"))
        rep = OpReport(op=op, params={"stub": True}, summary=summary, details=["A test stub, not a redesign."],
                       added_mm3=m.added_mm3, removed_mm3=m.removed_mm3, elements_before={"bodies": 1},
                       elements_after={"bodies": 1})
        out.append(Candidate(name=name, intent=intent, ops=[rep], stack=stack, metrics=m, result=res, mesh=cm,
                             heat=_heat(orig, cm)))
    if progress is not None:
        progress(ProgressEvent(stage="done", message="candidates scored", fraction=1.0))
    out.sort(key=lambda c: (c.metrics.fail_layers > 0, -c.metrics.volume_iou))
    return out


def save_candidate(candidate, folder) -> dict:
    from ajslice.lisp.emit import emit_lisp
    from ajslice.ui import _helpers as H
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    stem = H.safe_name(candidate.result.plan.name, "Candidate")     # <model>_optN, like the real save_candidate
    files = {"stl": folder / f"{stem}.stl", "plan_json": folder / f"{stem}_plan.json", "lsp": folder / f"{stem}.lsp",
             "summary_json": folder / f"{stem}_summary.json"}
    candidate.mesh.export(files["stl"])
    plan = candidate.result.plan
    files["plan_json"].write_text(H.plan_to_json(plan), encoding="utf-8")
    try:
        r = emit_lisp(plan, folder, name=stem)
        lsp = Path(getattr(r, "path", "") or folder / f"{stem}.lsp")
        if lsp != files["lsp"] and lsp.is_file():
            files["lsp"] = lsp
    except Exception:
        files["lsp"].write_text(";; stub", encoding="utf-8")
    files["summary_json"].write_text(json.dumps(dict(optimized=f"optimized: {candidate.name} (stub)"), indent=1),
                                     encoding="utf-8")
    return files


def diagnose(result):
    from ajslice.optimize.contracts import Diagnosis
    return Diagnosis(reasons=[], printable=False)


def install(monkeypatch=None) -> types.ModuleType:
    """Put this stub at `ajslice.optimize.candidates` (the real module wins when it exists)."""
    mod = types.ModuleType("ajslice.optimize.candidates")
    mod.optimize, mod.save_candidate, mod.diagnose = optimize, save_candidate, diagnose
    mod.__stub__ = True
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, "ajslice.optimize.candidates", mod)
        import ajslice.optimize as O
        monkeypatch.setattr(O, "candidates", mod, raising=False)
    else:
        sys.modules["ajslice.optimize.candidates"] = mod
        import ajslice.optimize as O
        O.candidates = mod
    return mod
