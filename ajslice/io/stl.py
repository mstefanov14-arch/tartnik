"""
ajslice.io.stl — load, inspect, scale/centre and lightly repair STL meshes.

All geometry is in millimetres once `prepare_mesh` has run.  Functions never
mutate the mesh they are given; they return a copy.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

log = logging.getLogger(__name__)


def load_mesh(path: str | Path, allow_empty: bool = False) -> trimesh.Trimesh:
    """Load an STL (or any trimesh-readable file) as a single processed Trimesh.

    `force='mesh'` flattens scenes; `process=True` merges duplicate vertices
    and drops degenerate faces so that `is_watertight` is meaningful.
    A missing file raises FileNotFoundError.  A file trimesh cannot parse, or one
    with no faces (an empty or garbage .stl reads as 0 faces), raises ValueError
    with one clear line (fix round A4) unless `allow_empty`, which returns an
    empty Trimesh instead (kept for callers that report it themselves).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        mesh = trimesh.load(str(path), force="mesh", process=True)
    except Exception as exc:                     # trimesh raises many types on garbage input
        if allow_empty:
            return trimesh.Trimesh()
        raise ValueError(f"{path.name}: not a mesh file trimesh can read "
                         f"({exc.__class__.__name__}: {exc})") from exc
    if not isinstance(mesh, trimesh.Trimesh):
        if allow_empty:
            return trimesh.Trimesh()
        raise ValueError(f"{path.name}: not a triangle mesh (trimesh read a {type(mesh).__name__})")
    if len(mesh.faces) == 0:
        if allow_empty:
            return mesh
        raise ValueError(f"{path.name}: no triangles — the file is empty or not a mesh "
                         f"({path.stat().st_size} bytes read as 0 faces)")
    log.info("loaded %s: %d faces, watertight=%s", path.name, len(mesh.faces), mesh.is_watertight)
    return mesh


def _component_face_counts(mesh: trimesh.Trimesh) -> list[int]:
    """Face count of every connected component (by face adjacency), descending."""
    if len(mesh.faces) == 0:
        return []
    comps = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    return sorted((len(c) for c in comps), reverse=True)


def mesh_report(mesh: trimesh.Trimesh) -> dict:
    """Health summary used by the CLI/UI before slicing."""
    counts = _component_face_counts(mesh)
    n_faces = int(len(mesh.faces))
    volume = float(mesh.volume) if mesh.is_volume else float(abs(mesh.volume))
    return {
        "faces": n_faces,
        "vertices": int(len(mesh.vertices)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "volume": volume,
        "bounds_mm": [[float(v) for v in row] for row in mesh.bounds],
        "extents_mm": [float(v) for v in mesh.extents],
        "n_components": len(counts),
        "largest_component_fraction": (counts[0] / n_faces) if counts and n_faces else 0.0,
    }


def prepare_mesh(mesh: trimesh.Trimesh, target_height_mm: Optional[float] = None,
                 scale: Optional[float] = None, center_xy: bool = True,
                 z_floor: bool = True, z_scale: Optional[float] = None) -> tuple[trimesh.Trimesh, str]:
    """Return a scaled / centred copy and a one-line note for the .lsp header.

    Exactly one of `target_height_mm` / `scale` may be given; neither = no scaling.
    Scaling is uniform so the Z extent becomes `target_height_mm`.  v0.6: `z_scale` (with `scale` only) gives Z its
    own factor — X / Y stay ×scale (`sizing.fit_box`, 'scale height separately', process rule).  With
    `z_floor` the lowest vertex is moved to z=0; with `center_xy` the XY
    bounding-box centre is moved to the origin (the shared AJ300 origin).
    """
    if target_height_mm is not None and scale is not None:
        raise ValueError("give target_height_mm or scale, not both")
    out = mesh.copy()
    src_extents = out.extents.copy()
    factor = 1.0
    if target_height_mm is not None:
        if target_height_mm <= 0:
            raise ValueError("target_height_mm must be > 0")
        z_ext = float(src_extents[2])
        if z_ext <= 0:
            raise ValueError("mesh has zero Z extent; cannot scale to height")
        factor = target_height_mm / z_ext
    elif scale is not None:
        if scale <= 0:
            raise ValueError("scale must be > 0")
        factor = float(scale)
    if z_scale is not None:
        if target_height_mm is not None:
            raise ValueError("z_scale goes with scale, not with target_height_mm")
        if not z_scale > 0:
            raise ValueError("z_scale must be > 0")
    fz = factor if z_scale is None else float(z_scale)
    if fz != factor:
        out.apply_transform(np.diag([factor, factor, fz, 1.0]))
    elif factor != 1.0:
        out.apply_scale(factor)
    shift = np.zeros(3)
    lo, hi = out.bounds
    if center_xy:
        shift[0] = -(lo[0] + hi[0]) / 2.0
        shift[1] = -(lo[1] + hi[1]) / 2.0
    if z_floor:
        shift[2] = -lo[2]
    if np.any(shift != 0):
        out.apply_translation(shift)
    ex = out.extents
    how = f"x{factor:.6g}" if fz == factor else f"x{factor:.6g} in X/Y and x{fz:.6g} in Z (height scaled separately)"
    note = (f"STL scaled {how} (source extents {src_extents[0]:.4g} x {src_extents[1]:.4g} x "
            f"{src_extents[2]:.4g} -> {ex[0]*1000:.1f} x {ex[1]*1000:.1f} x {ex[2]*1000:.1f} um)")
    if center_xy:
        note += ", XY centred on origin"
    if z_floor:
        note += ", base at z=0"
        if lo[2] < -1e-9:
            note += f" (model extended {-lo[2]*1000:.1f} um below z=0 and was lifted)"
        elif lo[2] > 1e-9:
            note += f" (model started {lo[2]*1000:.1f} um above z=0 and was lowered)"
    log.info(note)
    return out, note


def repair_if_needed(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, list[str]]:
    """Fill holes / fix normals only when the mesh is not watertight.

    Returns a (possibly repaired) copy and human-readable notes.  Repair is
    best-effort; the caller keeps going even if the mesh is still open.
    """
    notes: list[str] = []
    if mesh.is_watertight and mesh.is_winding_consistent:
        return mesh, notes
    out = mesh.copy()
    before = out.is_watertight
    if not out.is_winding_consistent:
        trimesh.repair.fix_normals(out)
        notes.append("fixed inconsistent face winding/normals")
    if not out.is_watertight:
        filled = trimesh.repair.fill_holes(out)
        notes.append(f"fill_holes -> {'closed' if filled else 'still open'}")
    if not out.is_watertight:
        broken = trimesh.repair.broken_faces(out)
        notes.append(f"mesh still not watertight ({len(broken)} broken faces); "
                     "slicing continues but polygons may be incomplete")
    elif not before:
        notes.append("mesh is now watertight")
    for n in notes:
        log.warning("repair: %s", n)
    return out, notes


def split_components(mesh: trimesh.Trimesh, min_volume_fraction: float = 1e-4
                     ) -> tuple[trimesh.Trimesh, list[str]]:
    """Drop stray shells whose volume is below `min_volume_fraction` of the total.

    Components are split by face adjacency (`only_watertight=False` so open
    shells are still kept if they are big).  Returns the kept mesh and notes.
    """
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh, []
    vols = np.array([abs(float(p.volume)) for p in parts])
    total = float(vols.sum())
    if total <= 0:
        # degenerate: fall back to face count
        vols = np.array([len(p.faces) for p in parts], dtype=float)
        total = float(vols.sum())
    keep = [p for p, v in zip(parts, vols) if v / total >= min_volume_fraction]
    dropped = len(parts) - len(keep)
    notes: list[str] = []
    if dropped:
        drop_faces = sum(len(p.faces) for p, v in zip(parts, vols) if v / total < min_volume_fraction)
        notes.append(f"dropped {dropped} tiny shell(s) ({drop_faces} faces, "
                     f"< {min_volume_fraction:.0e} of total volume)")
        log.info(notes[-1])
    if not keep:
        return mesh, ["no component passed the volume filter; mesh left unchanged"]
    if len(keep) == 1:
        return keep[0], notes
    merged = trimesh.util.concatenate(keep)
    return merged, notes
