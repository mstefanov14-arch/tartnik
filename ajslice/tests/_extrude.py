"""Test helper (v0.6): extrude a shapely (multi)polygon with holes into a closed trimesh — caps from shapely's
constrained Delaunay triangulation (no triangulation engine needed), side walls from the rings.  SYNTHETIC test
geometry only."""
from __future__ import annotations

import numpy as np
import shapely
import trimesh
from shapely.geometry.polygon import orient


def extrude(geom, height_mm: float) -> trimesh.Trimesh:
    parts = []
    for poly in shapely.get_parts(geom):
        poly = orient(poly, sign=1.0)
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        V, F = [], []
        for t in tris:
            c = np.asarray(t.exterior.coords)[:3]
            if (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0]) < 0:
                c = c[::-1]
            i = len(V)
            V += [(x, y, height_mm) for x, y in c] + [(x, y, 0.0) for x, y in c[::-1]]
            F += [(i, i + 1, i + 2), (i + 3, i + 4, i + 5)]
        for ring in [poly.exterior, *poly.interiors]:
            c = np.asarray(ring.coords)
            for (x0, y0), (x1, y1) in zip(c[:-1], c[1:]):
                i = len(V)
                V += [(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, height_mm), (x0, y0, height_mm)]
                F += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
        m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), process=True)
        m.merge_vertices()
        parts.append(m)
    out = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    out.fix_normals()
    return out
