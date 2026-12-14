"""
ajslice.slicer.fillets — square off 3D edge fillets / chamfers (v0.4.2, process rule).

maintainer (recorded date): "why did the hex scraper fail? it looks like there's just a fillet on the outer edge of the
stl (and likely on other 3D parts) given our small scale, it might be worth calculating 3D (2D fillets like the cable
holder are fine) back to their traditional sharp geometry for ease of printing."

A 3D edge fillet rounds a HORIZONTAL edge — where a side wall meets the bottom (or a flat top) face.  At our scale an
FDM model's 0.5–1 mm fillet becomes a few µm to tens of µm, and a bottom one makes the first layers smaller than the
wall above them: an overhang right at the substrate.  A 2D fillet rounds a VERTICAL edge (a corner of an extruded
profile, the cable holder's): its faces are vertical, every layer has the same section, and it is left alone.

Detection (on the scaled mesh, ours, [ASSUMED]):
    candidates  sloped faces — not vertical (|n_z| > sin 5°) and not flat (z-extent ≤ a float tolerance)
    regions     edge-connected groups of down-facing (bottom fillets) / up-facing (top fillets) candidates
    bottom      a down-facing region that reaches the base plane (its lowest vertex at z_min) and whose only
                neighbours are the flat base faces and near-vertical wall faces — i.e. a band between the bottom
                face and the side wall, nothing else
    top         an up-facing region whose only neighbours are flat (horizontal) faces and near-vertical wall faces,
                with a flat face along its top (the top face) and a wall along its bottom
    size        z-extent ≤ FILLET_MAX_DROPLETS × droplet (60 µm at 30 µm) [ASSUMED] — a bigger slope is a design
                feature (a cone, a dome, the vase's flaring ridges), not an edge round, and is left for SUPPORT;
                v0.5.1: and a footprint at least droplet / 30 wide (narrower = mesh noise,
                FILLET_MIN_WIDTH_DROPLETS) [ASSUMED]
Squaring off: footprint F = the union of the region's faces projected onto XY (the ring between the base / top face
edge and the wall).  Every layer whose slice plane lies within the region's z-range gets section ∪ F — the wall
continued straight down to the bottom face (or up to the top face): the traditional sharp edge.  The region's faces
are dropped from the mesh OVERHANG check (that surface is no longer printed).  Off with
`slice_mesh_obj(..., square_fillets=False)` / CLI `--keep-fillets`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import shapely
import trimesh

#: [ASSUMED] (parent, 2026-10-25) — maintainer to confirm: the tallest edge round that is squared off, in droplets
FILLET_MAX_DROPLETS = 2.0
#: faces within this angle of vertical are side walls (5°, ours)
WALL_TOL_DEG = 5.0
#: [ASSUMED] (parent, v0.5.1, 2026-10-26) — a region whose footprint is narrower than droplet / 30 (1 µm at 30 µm)
#: is mesh noise, not an edge round. user/process articulated manta (an open mesh, 22 bodies) gave 373 "fillets", 372 of
#: them 0.0–0.3 µm wide — nothing a droplet could resolve. Height is NOT a criterion: a 2 µm tall, 100 µm wide bottom
#: chamfer is a real shelf at the substrate (test_v042).
FILLET_MIN_WIDTH_DROPLETS = 1.0 / 30.0


@dataclass
class EdgeFillet:
    kind: str                       # "bottom" | "top"
    z0_mm: float
    z1_mm: float
    footprint: object               # shapely (Multi)Polygon, mm
    faces: np.ndarray               # face indices of the region
    width_mm: float                 # ≈ ring width (2·area / perimeter of the footprint)
    min_incl_deg: float             # flattest face (0 = horizontal)
    layers: list = field(default_factory=list)   # k of the layers it changed
    added_mm2: float = 0.0          # total section area added over those layers

    def as_dict(self) -> dict:
        return {"kind": self.kind, "z0_um": round(self.z0_mm * 1000, 3), "z1_um": round(self.z1_mm * 1000, 3),
                "height_um": round((self.z1_mm - self.z0_mm) * 1000, 3), "width_um": round(self.width_mm * 1000, 2),
                "faces": int(len(self.faces)), "layers": [int(k) for k in self.layers],
                "added_um2": round(self.added_mm2 * 1e6, 1), "min_incl_deg": round(self.min_incl_deg, 2)}


def find_edge_fillets(mesh: trimesh.Trimesh, droplet_mm: float, *, max_droplets: Optional[float] = None,
                      z_tol_mm: float = 1e-6) -> list[EdgeFillet]:
    """Bottom and top 3D edge fillets / chamfers of a (scaled, base-at-z_min) mesh — see the module docstring."""
    if mesh is None or len(mesh.faces) == 0:
        return []
    max_h = (FILLET_MAX_DROPLETS if max_droplets is None else max_droplets) * droplet_mm
    if max_h <= 0:
        return []
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    tz = V[:, 2][F]
    zmin = float(V[:, 2].min())
    n = np.asarray(mesh.face_normals)
    flat = (tz.max(axis=1) - tz.min(axis=1)) <= z_tol_mm
    wall = np.abs(n[:, 2]) <= math.sin(math.radians(WALL_TOL_DEG))
    on_base = flat & np.all(tz <= zmin + z_tol_mm, axis=1)
    adj = np.asarray(mesh.face_adjacency)
    if len(adj) == 0:
        return []
    out: list[EdgeFillet] = []
    for kind, cand in (("bottom", (n[:, 2] < -1e-9) & ~flat & ~wall), ("top", (n[:, 2] > 1e-9) & ~flat & ~wall)):
        idx = np.nonzero(cand)[0]
        if not len(idx):
            continue
        both = cand[adj[:, 0]] & cand[adj[:, 1]]
        for comp in trimesh.graph.connected_components(adj[both], nodes=idx, min_len=1):
            c = np.asarray(sorted(comp), dtype=np.int64)
            z0, z1 = float(tz[c].min()), float(tz[c].max())
            if z1 - z0 > max_h + z_tol_mm:
                continue
            mask = np.zeros(len(F), dtype=bool)
            mask[c] = True
            cut = adj[mask[adj[:, 0]] ^ mask[adj[:, 1]]]
            if not len(cut):
                continue
            nb = np.where(mask[cut[:, 0]], cut[:, 1], cut[:, 0])
            if kind == "bottom":
                if z0 > zmin + z_tol_mm or not on_base[nb].any() or not wall[nb].any():
                    continue
                if not np.all(on_base[nb] | wall[nb]):
                    continue
            else:
                top_flat = flat[nb] & (n[nb, 2] > 0) & (tz[nb].max(axis=1) >= z1 - z_tol_mm)
                if not top_flat.any() or not wall[nb].any() or not np.all((flat[nb] & (n[nb, 2] > 0)) | wall[nb]):
                    continue
            tris = [shapely.Polygon(t[:, :2]) for t in mesh.triangles[c]]
            tris = [t for t in tris if t.is_valid and t.area > 0]
            if not tris:
                continue
            eps = 1e-6
            fp = shapely.union_all(tris).buffer(eps, join_style="mitre").buffer(-eps, join_style="mitre")
            if fp.is_empty:
                continue
            incl = np.degrees(np.arccos(np.clip(np.abs(n[c, 2]), 0.0, 1.0)))
            width = 2.0 * fp.area / fp.length if fp.length > 0 else 0.0
            if width < FILLET_MIN_WIDTH_DROPLETS * droplet_mm:
                continue                                  # v0.5.1: mesh noise (FILLET_MIN_WIDTH_DROPLETS), left as drawn
            out.append(EdgeFillet(kind=kind, z0_mm=z0, z1_mm=z1, footprint=fp, faces=c, width_mm=width,
                                  min_incl_deg=float(incl.min())))
    out.sort(key=lambda f: (f.z0_mm, f.kind))
    return out


def square_off(layers: list, fillets: list[EdgeFillet]) -> int:
    """Union each fillet's footprint into the sections of the layers whose slice plane lies in its z-range
    (in place).  Returns the number of layers changed."""
    if not fillets:
        return 0
    from .slice import clean_polygons
    changed = set()
    for f in fillets:
        for L in layers:
            if not (f.z0_mm - 1e-9 <= L.z_mm <= f.z1_mm + 1e-9) or not L.polygons:
                continue
            before = shapely.union_all(list(L.polygons))
            after = shapely.union_all([before, f.footprint])
            add = float(after.area - before.area)
            if add <= 1e-12:
                continue
            L.polygons = clean_polygons(shapely.get_parts(after))
            f.layers.append(L.k)
            f.added_mm2 += add
            changed.add(L.k)
    return len(changed)
