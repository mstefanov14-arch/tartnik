"""
ajslice.slicer.slice — mesh → list[SliceLayer] of shapely polygons (mm).

Loop assembly and nesting are trimesh's (SPEC rule 6: never hand-rolled segment chaining):
`trimesh.intersections.mesh_multiplane` gives the plane/triangle segments, trimesh's own vertex merge
(`grouping.unique_rows`, `tol_path.merge_digits`), scipy depth-first traversal, `graph.fill_traversals`
and `Path2D.polygons_full` turn them into polygons with holes.  For a +Z normal the per-plane 2D frame is
a pure Z translation, so XY stays absolute (verified against `section().to_2D()` in v0.1, and by
`test_slice_keeps_absolute_xy`).

Two engines, same polygons (equivalence-tested on every Eiffel layer and the synthetic meshes):

* ``"trimesh"`` — v0.1 path, `trimesh.load_path(segments).polygons_full` per plane.  Kept as the reference.
* ``"fast"`` (default) — three changes that cannot alter any kept polygon (ours, 2026-10-23 profiling):
    0. each plane classifies only the faces whose z-range reaches it (`mesh_plane(local_faces=…)`);
       `mesh_multiplane` re-classifies every face for every plane (O(faces × planes)).
    1. trimesh's `graph.traversals` calls scipy `depth_first_order` once per loop and every call
       re-validates and transposes the whole COO graph of the plane → O(loops × segments) per plane
       (1.6–2.1 s for one 900-hole lattice layer).  Here the graph is built ONCE per plane as a symmetric
       float64 CSR matrix and traversed with ``directed=True`` (identical DFS on a symmetric graph).
    2. A closed contour whose bounding box touches no other contour's box can neither contain nor be
       contained by another, so it becomes a hole-free polygon on its own.  If the short side of its
       minimum rotated rectangle (computed from its vertices, = the polygon's MRR) is below min trace it
       is counted as sub-trace and removed BEFORE assembly — the same first test `_filter_subtrace`
       applies.  On the Eiffel at 750 µm this removes 24,8xx of ~24,9xx loops before trimesh sees them.
  Any exception in the fast path falls back to the reference path for that plane.

After assembly (both engines): holes narrower than min trace are filled — printed over, counted in
``stats["closed_subtrace_holes"]`` (fix round A5, [ASSUMED]) — then contours narrower than min trace are
dropped and counted (`SliceLayer.dropped_subtrace`).

Polygons of a layer are returned in a canonical order (centroid y, then x), so both engines and any
vertex order of the source mesh give the same list.

A plane that touches the mesh (1.7a, row A): trimesh counts a vertex within 1e-8 mm of a plane as ON it, and a ring of
vertices lying on a tangent plane then comes back as every edge twice — a filled disc, which swallowed another part
as its hole (QA's `rings_round`: two linked rings read as one body).  A plane a few nm off the vertices is no better
(the two circles of the cut are closer than the path merge, 1e-5 mm, and fuse).  So a plane that touches the mesh — an edge
within `TOUCH_BAND_MM` of it whose two faces both rise to one side, or such a vertex whose neighbours all do
(`touching_planes`) — is cut a hair below or above instead: at the nearer of the nearest heights clear of every vertex by
`TOUCH_BAND_MM` on each side, within `TOUCH_SEARCH_MM` (`touch_cuts`, `plane_cuts`).  Every other plane is cut exactly
as before.
"""
from __future__ import annotations

import logging
import time
from typing import Iterable, Optional

import numpy as np
import shapely
import trimesh
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse import csgraph
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from ..assumptions import Assumption, register
from ..model import ProcessProfile, SliceLayer

log = logging.getLogger(__name__)

_CHUNK = 64   # planes per mesh_multiplane call (bounds peak memory on big meshes)
ENGINES = ("fast", "trimesh")

#: vertices closer than this to a slice plane are on it; where they make a tangent edge or an apex the plane touches the
#: mesh and is cut a hair below or above instead, this far clear of every vertex (1.7a A1)
#: [ASSUMED] (ours): 2 × trimesh's path merge (1e-5 mm); on QA's rings_round a cut 1e-6 mm off the tangent vertices
#: already gives the parts of each shell, 1e-7 mm does not
TOUCH_BAND_MM = 2e-5
#: how far from a touching plane its clear cuts are looked for, each side [ASSUMED] (ours): 5 % of a 2 µm layer
TOUCH_SEARCH_MM = 1e-4
#: how far from a plane lying on flat faces its clear cuts are looked for, each side (1.7a A12, row AA) [ASSUMED] (ours):
#: a part rebuilt from its layers and cut again had 943 vertices within 0.1 µm of the plane and clean sections 0.2 µm
#: either side (A4's trace); 0.5 µm stays in the layer's own half for layers of 1 µm and more
FACE_SEARCH_MM = 5e-4
#: a face this close to horizontal is flat (`on_faces`) [ASSUMED] (ours): the sliver faces of SYNTH_v160_sphere near its
#: pole (≤ 0.5 µm², 21–23° from horizontal, all three vertices within 0.1 µm of layer 3's plane at preset 300-NMC) are no
#: flat face; flat faces whose vertices lie up to 95 nm off the plane at random tilt 0.4–3.6° (median) on 1–2 µm
#: triangles (the test's step)
FACE_FLAT_DEG = 10.0
#: a flat face whose three vertices all lie this close to a slice plane lies ON it: the cut at the plane's own height is
#: then degenerate (nothing for a part's top face, a doubled outline for a step) and the plane is cut a hair below and
#: above instead (`on_faces`, `plane_cuts`).  [ASSUMED] (ours): 2 nm — above the rounding of a float32 STL coordinate
#: (0.6 nm at 10 mm) and far below anything a model means.  It was `TOUCH_SEARCH_MM` (0.1 µm) as A12 first built it:
#: the release's nightly run then showed the rule firing on 18 of 375 planes of the Eiffel tower at 750 µm, none of
#: them on a face (no flat face within 1 nm of any plane; one within 20 nm) — planes whose own cut is clean and was
#: right.  Its sections moved (`dropped_subtrace` 24,815 → 24,680) and the two engines' dropped counts parted on two
#: mixed planes (test_eiffel.py, 2026-11-24).  A face that is only NEAR a plane is cut at the plane, as before 1.7a.
FACE_ON_MM = 2e-6

register(Assumption(
    "FACE_FLAT_DEG", __name__, lambda: FACE_FLAT_DEG, "°",
    "a face of the model tilted less than this from horizontal, lying on a slice plane, is a flat face on it (the plane "
    "is cut a hair below and above it)", "ours, 1.7a [ASSUMED]", "", "inner"))
register(Assumption(
    "FACE_ON_MM", __name__, lambda: FACE_ON_MM * 1.0e6, "nm",
    "a flat face of the model whose three corners all lie this close to a slice plane lies on it (the plane is then cut "
    "a hair below and above; a face that is only near the plane is cut at the plane)", "ours, 1.7.1 [ASSUMED]", "", "inner"))
register(Assumption(
    "FACE_SEARCH_MM", __name__, lambda: FACE_SEARCH_MM * 1000.0, "µm",
    "how far above or below a slice plane lying on flat faces of the model its clear cuts may lie (the layer shows "
    "the solid on the side where it is, never the faces' own outline)", "ours, 1.7a [ASSUMED]", "", "inner"))
register(Assumption(
    "TOUCH_BAND_MM", __name__, lambda: TOUCH_BAND_MM * 1000.0, "µm",
    "a slice plane this close to a tangent edge or a lone corner of the mesh is cut a hair below or above instead, "
    "this far clear of every corner (a plane on a tangent read two linked parts as one)", "ours, 1.7a [ASSUMED]", "", "inner"))
register(Assumption(
    "TOUCH_SEARCH_MM", __name__, lambda: TOUCH_SEARCH_MM * 1000.0, "µm",
    "how far above or below such a plane its clear cut may lie", "ours, 1.7a [ASSUMED]", "", "inner"))


# --------------------------------------------------------------------------- #
# polygon helpers (shared with classify / scale)
# --------------------------------------------------------------------------- #
def polygon_min_width(poly: Polygon) -> float:
    """Shortest side of the minimum rotated rectangle — a cheap upper bound on
    the local width that is exact for straight walls and discs."""
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return 0.0
    c = np.asarray(mrr.exterior.coords)
    if len(c) < 4:
        return 0.0
    sides = np.hypot(*(c[1:] - c[:-1]).T)
    return float(sides.min())


def polygon_mrr_dims(poly: Polygon) -> tuple[float, float]:
    """(short, long) side lengths of the minimum rotated rectangle."""
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return 0.0, 0.0
    c = np.asarray(mrr.exterior.coords)
    sides = np.hypot(*(c[1:] - c[:-1]).T)
    return float(sides.min()), float(sides.max())


def is_thinner_than(poly: Polygon, width_mm: float) -> bool:
    """True when the polygon has no interior point farther than width/2 from the
    boundary, i.e. an erosion by width/2 leaves nothing.  This is the robust
    'minimum width' test (handles L-shapes and thin slivers of large area)."""
    if width_mm <= 0:
        return False
    core = poly.buffer(-width_mm / 2.0)
    # a polygon exactly `width_mm` wide erodes to a zero-area sliver, not to empty
    return core.is_empty or core.area <= 1e-6 * poly.area


def clean_polygons(geoms: Iterable) -> list[Polygon]:
    """Make polygons valid (buffer(0)), explode multipolygons, drop empties,
    and orient exterior CCW / holes CW."""
    out: list[Polygon] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type == "Polygon":
            parts = [g]
        elif g.geom_type == "MultiPolygon":
            parts = list(g.geoms)
        elif g.geom_type == "GeometryCollection":
            parts = [p for p in g.geoms if p.geom_type == "Polygon"]
        else:
            continue
        for p in parts:
            if p.is_empty or p.area <= 0:
                continue
            out.append(orient(p, sign=1.0))
    return out


def _canonical(polys: list[Polygon]) -> list[Polygon]:
    """Deterministic in-layer order: centroid y, then x (rounded to 1 nm)."""
    def key(p: Polygon):
        c = p.centroid
        return (round(c.y, 6), round(c.x, 6), -round(p.area, 12))
    return sorted(polys, key=key)


# --------------------------------------------------------------------------- #
# per-plane assembly
# --------------------------------------------------------------------------- #
def _reference_polygons(segments: np.ndarray) -> list[Polygon]:
    """v0.1 path: trimesh.load_path → polygons_full."""
    if len(segments) == 0:
        return []
    try:
        polys = trimesh.load_path(segments).polygons_full
    except Exception as exc:  # pragma: no cover - trimesh raises on garbage
        log.warning("polygons_full failed: %s", exc)
        return []
    return clean_polygons(polys)


def _dfs_traversals_csr(edges: np.ndarray, n_nodes: int) -> list[np.ndarray]:
    """trimesh.graph.traversals(edges, 'dfs') with the sparse graph built once.

    trimesh sorts every edge (a < b), builds a COO matrix and calls scipy's UNDIRECTED DFS, which
    at each node takes the first unvisited neighbour from the CSR row (neighbours > node, ascending)
    and only then from the transposed row (neighbours < node, ascending).  The visiting order matters
    where contours touch at a shared vertex (fill_traversals splits loops there), so this builds a
    DIRECTED CSR whose row i is exactly [greater neighbours ↑] + [lesser neighbours ↑] and runs the
    directed DFS: same start order (leaves first, then the rest, ascending), same traversals, but no
    per-call COO→CSR validation and transpose."""
    e = np.sort(edges, axis=1)
    e = e[e[:, 0] != e[:, 1]]                                  # self-loops never change a DFS
    e = np.unique(e, axis=0)                                   # duplicates are summed away by scipy
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    cls = np.concatenate([np.zeros(len(e), np.int8), np.ones(len(e), np.int8)])   # 0 = greater
    order = np.lexsort((cols, cls, rows))
    indices = cols[order].astype(np.int32)
    indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    np.cumsum(np.bincount(rows, minlength=n_nodes), out=indptr[1:])
    g = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(n_nodes, n_nodes))
    g.has_sorted_indices = False                               # keep our row order as stored
    bincount = np.bincount(np.sort(edges, axis=1).ravel(), minlength=n_nodes)
    starts = np.concatenate((np.nonzero(bincount == 1)[0], np.nonzero(bincount > 1)[0]))
    visited = np.zeros(n_nodes + 1, dtype=bool)
    out: list[np.ndarray] = []
    for s in starts:
        if visited[s]:
            continue
        ordered = csgraph.depth_first_order(g, i_start=int(s), return_predecessors=False,
                                            directed=True).astype(np.int64)
        out.append(ordered)
        visited[ordered] = True
    return out


def _assemble(vertices: np.ndarray, edges: np.ndarray) -> list[Polygon]:
    """trimesh Path2D from merged vertices + edges (as edges_to_path builds it) → polygons_full."""
    from trimesh.graph import fill_traversals
    from trimesh.path.entities import Line
    from trimesh.path.path import Path2D

    if len(edges) == 0:
        return []
    nodes, inv = np.unique(edges, return_inverse=True)
    e = inv.reshape((-1, 2)).astype(np.int64)
    dfs = _dfs_traversals_csr(np.sort(e, axis=1), len(nodes))
    conn = fill_traversals(dfs, edges=e)
    path = Path2D(entities=[Line(d) for d in conn], vertices=vertices[nodes], process=False)
    return clean_polygons(path.polygons_full)


def _mrr_short_sides(points: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """Short side of the minimum rotated rectangle of each labelled point set (NaN if degenerate)."""
    order = np.argsort(labels, kind="stable")
    mp = shapely.multipoints(points[order], indices=labels[order])
    mrr = shapely.minimum_rotated_rectangle(mp)
    short = np.full(n, np.nan)
    is_poly = shapely.get_type_id(mrr) == 3
    if not is_poly.any():
        return short
    coords, idx = shapely.get_coordinates(mrr[is_poly], return_index=True)
    which = np.nonzero(is_poly)[0]
    seg = np.hypot(*(coords[1:] - coords[:-1]).T)
    same = idx[1:] == idx[:-1]
    seg_owner = idx[:-1][same]
    seg = seg[same]
    mins = np.full(len(which), np.inf)
    np.minimum.at(mins, seg_owner, seg)
    short[which] = mins
    return short


def _fast_polygons(segments: np.ndarray, faces: np.ndarray, normals: np.ndarray, min_trace: float,
                   stats: Optional[dict], dropped_out: Optional[list] = None,
                   lost_out: Optional[list] = None) -> tuple[list[Polygon], int, float]:
    """(polygons, n_prefiltered_subtrace, prefiltered_area_mm2) for one plane; v0.4.2: the prefiltered contours
    are assembled into polygons and appended to `dropped_out` (display only); v1.1: the prefiltered loops that no
    polygon came back for get (area mm², x, y of their box centre) appended to `lost_out` — widening cannot print them,
    and the layer's flag says where they are (`slicer.widen.thin_wall_flags`)."""
    from trimesh import grouping
    from trimesh.constants import tol_path

    pts = segments.reshape((-1, 2))
    unique, inverse = grouping.unique_rows(pts, digits=tol_path.merge_digits)
    verts = pts[unique]
    edges = inverse.reshape((-1, 2)).astype(np.int64)
    n = len(verts)
    g = coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    n_comp, lab_v = csgraph.connected_components(g, directed=False)
    lab_e = lab_v[edges[:, 0]]
    deg = np.bincount(edges.ravel(), minlength=n)
    nv = np.bincount(lab_v, minlength=n_comp)
    ne = np.bincount(lab_e, minlength=n_comp)
    irregular = np.bincount(lab_v[deg != 2], minlength=n_comp)
    closed = (nv == ne) & (irregular == 0) & (nv >= 3)
    if stats is not None:
        leaves = np.bincount(lab_v[deg == 1], minlength=n_comp)
        n_open = int(np.count_nonzero(leaves))
        stats["open_contours"] = stats.get("open_contours", 0) + n_open
        stats["layers_with_open_contours"] = stats.get("layers_with_open_contours", 0) + int(n_open > 0)

    drop = np.zeros(n_comp, dtype=bool)
    if min_trace > 0 and closed.any():
        lo = np.full((n_comp, 2), np.inf)
        hi = np.full((n_comp, 2), -np.inf)
        np.minimum.at(lo, lab_v, verts)
        np.maximum.at(hi, lab_v, verts)
        boxes = shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1])
        a, b = shapely.STRtree(boxes).query(boxes, predicate="intersects")
        overlapping = np.bincount(a[a != b], minlength=n_comp) > 0
        cand = np.nonzero(closed & ~overlapping)[0]
        if len(cand):
            sel = np.nonzero(np.isin(lab_v, cand))[0]
            short = _mrr_short_sides(verts[sel], np.searchsorted(cand, lab_v[sel]), len(cand))
            drop[cand[np.isfinite(short) & (short < min_trace)]] = True
    n_pre = int(drop.sum())
    area_pre = 0.0
    if n_pre:
        # oriented shoelace per contour (segment direction from the face normal): stats only
        de = drop[lab_e]
        p0, p1 = segments[de, 0], segments[de, 1]
        nxy = normals[faces[de], :2]
        d = p1 - p0
        flip = (d[:, 1] * nxy[:, 0] - d[:, 0] * nxy[:, 1]) < 0
        p0f = np.where(flip[:, None], p1, p0)
        p1f = np.where(flip[:, None], p0, p1)
        cross = p0f[:, 0] * p1f[:, 1] - p1f[:, 0] * p0f[:, 1]
        per = np.bincount(lab_e[de], weights=cross, minlength=n_comp)
        area_pre = float(np.abs(0.5 * per[drop]).sum())
        if dropped_out is not None:
            got: list = []
            try:
                got = _assemble(verts, edges[de])
                dropped_out.extend(got)
            except Exception:                     # display only — never fatal
                log.debug("dropped subtrace contour assembly failed (display only)", exc_info=True)
            if lost_out is not None and len(got) < n_pre:
                comps = np.nonzero(drop)[0]
                first = np.full(n_comp, -1, dtype=np.int64)
                first[lab_v[::-1]] = np.arange(n - 1, -1, -1)             # one vertex of each loop
                pts = shapely.points(verts[first[comps]])
                found = np.zeros(len(comps), dtype=bool)
                if got:
                    hit, _ = shapely.STRtree(got).query(pts, predicate="dwithin", distance=1e-7)
                    found[np.unique(hit)] = True
                for c in comps[~found]:
                    lost_out.append((float(abs(0.5 * per[c])), float((lo[c, 0] + hi[c, 0]) / 2.0),
                                     float((lo[c, 1] + hi[c, 1]) / 2.0)))
    keep_e = ~drop[lab_e]
    polys = _assemble(verts, edges[keep_e]) if keep_e.any() else []
    return polys, n_pre, area_pre


_FACE_MARGIN = 1e-6   # mm; ≫ trimesh tol.merge (1e-8), so the face subset is a superset of the hits


def _plane_segments(mesh, vz: np.ndarray, zmin: np.ndarray, zmax: np.ndarray,
                    hs: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """`trimesh.intersections.mesh_multiplane` for a +Z normal, but each plane only classifies the
    faces whose z-range reaches it (`mesh_plane(local_faces=…)`, ascending face order → identical
    segments in identical order; 375/375 Eiffel planes bit-identical).  The 2D frame of a +Z plane
    through the origin is a pure z translation, so the 2D segments are the 3D x, y.  `mesh` = a trimesh or
    a `MeshArrays` (only ``.vertices`` / ``.faces`` are read)."""
    lo, hi = float(hs.min()) - _FACE_MARGIN, float(hs.max()) + _FACE_MARGIN
    chunk = np.nonzero((zmin <= hi) & (zmax >= lo))[0]
    czmin, czmax = zmin[chunk], zmax[chunk]
    lines, faces = [], []
    for h in hs:
        h = float(h)
        local = chunk[(czmin <= h + _FACE_MARGIN) & (czmax >= h - _FACE_MARGIN)]
        if len(local) == 0:
            lines.append(np.zeros((0, 2, 2)))
            faces.append(np.zeros(0, dtype=np.int64))
            continue
        seg3, idx = trimesh.intersections.mesh_plane(
            mesh, plane_normal=[0.0, 0.0, 1.0], plane_origin=[0.0, 0.0, h], return_faces=True,
            local_faces=local, cached_dots=vz - h)
        lines.append(np.ascontiguousarray(seg3[:, :, :2]))
        faces.append(np.asarray(idx, dtype=np.int64))
    return lines, faces


class MeshArrays:
    """The plain arrays the per-plane section needs (v0.3): vertices, faces, face normals and the per-face
    z-range.  Cheap to pickle — this is what goes to a worker process (spawn-safe on Windows), never the
    trimesh object.  `mesh_plane` only reads ``.vertices`` and ``.faces``, so this object stands in for the
    mesh there."""

    __slots__ = ("vertices", "faces", "normals", "vz", "zmin", "zmax", "_vz_sorted", "_edges", "_flat")

    def __init__(self, vertices, faces, normals) -> None:
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        self.faces = np.ascontiguousarray(faces, dtype=np.int64)
        self.normals = np.ascontiguousarray(normals, dtype=np.float64)
        self.vz = self.vertices[:, 2]
        fz = self.vz[self.faces] if len(self.faces) else np.zeros((0, 3))
        self.zmin, self.zmax = fz.min(axis=1), fz.max(axis=1)
        self._vz_sorted = None
        self._edges = None
        self._flat = None

    @property
    def flat(self) -> tuple:
        """The flat faces — three vertices within 2 × `TOUCH_SEARCH_MM` in z, tilted at most `FACE_FLAT_DEG` — as (their
        lowest z, their highest z), ordered by the lowest (made on first use: `on_faces`)."""
        if self._flat is None:
            f = np.nonzero((self.zmax - self.zmin <= 2.0 * TOUCH_SEARCH_MM)
                           & (np.abs(self.normals[:, 2]) >= np.cos(np.radians(FACE_FLAT_DEG))))[0]
            o = np.argsort(self.zmin[f], kind="stable")
            self._flat = (self.zmin[f][o], self.zmax[f][o])
        return self._flat

    @property
    def vz_sorted(self) -> np.ndarray:
        """The vertices' z, sorted (made on first use: `touching_planes`)."""
        if self._vz_sorted is None:
            self._vz_sorted = np.sort(self.vz)
        return self._vz_sorted

    @property
    def edges(self) -> tuple:
        """(unique edges (E, 2), the edges with exactly two faces (M, 2), their faces' third vertices (M, 2)) — made on
        first use, only for a mesh with a vertex near a plane (`touching_planes`)."""
        if self._edges is None:
            f = self.faces
            e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            t = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
            e.sort(axis=1)
            order = np.lexsort((e[:, 1], e[:, 0]))
            e, t = e[order], t[order]
            first = np.ones(len(e), dtype=bool)
            first[1:] = np.any(e[1:] != e[:-1], axis=1)
            starts = np.nonzero(first)[0]
            counts = np.diff(np.append(starts, len(e)))
            two = starts[counts == 2]
            self._edges = (e[starts], e[two], np.column_stack([t[two], t[two + 1]]))
        return self._edges

    @classmethod
    def of(cls, mesh: trimesh.Trimesh) -> "MeshArrays":
        return cls(mesh.vertices, mesh.faces, mesh.face_normals)

    def __getstate__(self):
        return (self.vertices, self.faces, self.normals)

    def __setstate__(self, state):
        self.__init__(*state)


def _touches(arr: MeshArrays, h: float) -> bool:
    """True when the mesh touches the plane at `h` (vertices within `TOUCH_BAND_MM` are "on" it): an edge on the plane
    whose two faces both rise to the same side (a tangent: the lowest circle of a ring lying flat), or a vertex on the
    plane whose every neighbour is off it on one side (an apex, a pole).  A flat face lying on the plane, or a wall
    vertex with the surface going on through the plane, is no touch: trimesh cuts those cleanly."""
    d = arr.vz - h
    side = np.zeros(len(d), dtype=np.int8)
    side[d >= TOUCH_BAND_MM] = 1
    side[d <= -TOUCH_BAND_MM] = -1
    on = side == 0
    uniq, e2, t2 = arr.edges
    if len(e2):
        s1, s2 = side[t2[:, 0]], side[t2[:, 1]]
        if np.any(on[e2[:, 0]] & on[e2[:, 1]] & (s1 != 0) & (s1 == s2)):
            return True
    if len(uniq):
        a, b = uniq[:, 0], uniq[:, 1]
        nb_on, nb_up, nb_down = (np.zeros(len(d), dtype=bool) for _ in range(3))
        for x, y in ((a, b), (b, a)):
            nb_on[x[side[y] == 0]] = True
            nb_up[x[side[y] == 1]] = True
            nb_down[x[side[y] == -1]] = True
        if np.any(on & ~nb_on & (nb_up != nb_down)):
            return True
    return False


def touching_planes(arr: MeshArrays, heights) -> np.ndarray:
    """True for each height where the mesh touches the plane (`_touches`; 1.7a A1).  Only a plane with a vertex closer
    than `TOUCH_BAND_MM` is looked at."""
    hs = np.asarray(heights, dtype=float)
    vs = arr.vz_sorted
    if len(vs) == 0 or len(hs) == 0:
        return np.zeros(len(hs), dtype=bool)
    i = np.searchsorted(vs, hs)
    above = np.abs(vs[np.clip(i, 0, len(vs) - 1)] - hs)
    below = np.abs(hs - vs[np.clip(i - 1, 0, len(vs) - 1)])
    near = np.minimum(above, below) < TOUCH_BAND_MM
    out = np.zeros(len(hs), dtype=bool)
    for k in np.nonzero(near)[0]:
        out[k] = _touches(arr, float(hs[k]))
    return out


def on_faces(arr: MeshArrays, heights) -> np.ndarray:
    """True for each height where the plane lies on flat faces of the mesh: some flat face (`MeshArrays.flat`) has all
    three vertices within `FACE_ON_MM` of it (a part's top or bottom, a step, layer faces of a part rebuilt from its
    layers; 1.7a A12, row AA; the band narrowed from `TOUCH_SEARCH_MM` at the release, see `FACE_ON_MM`)."""
    hs = np.asarray(heights, dtype=float)
    lo, hi = arr.flat
    out = np.zeros(len(hs), dtype=bool)
    if len(lo) == 0 or len(hs) == 0:
        return out
    a = np.searchsorted(lo, hs - FACE_ON_MM, side="left")
    b = np.searchsorted(lo, hs + FACE_ON_MM, side="right")
    for k in np.nonzero(b > a)[0]:
        out[k] = bool(np.any(hi[a[k]:b[k]] <= hs[k] + FACE_ON_MM))
    return out


def touch_cuts(arr: MeshArrays, h: float, reach: Optional[float] = None) -> tuple:
    """Where a touching plane at `h` is cut instead: (below, above), the nearest heights on each side at least
    `TOUCH_BAND_MM` from every vertex and within `TOUCH_SEARCH_MM` (or ``reach``) of `h`; a side with no such height
    within reach is left out, and with neither side ``(h,)`` (the plane as it is)."""
    reach = TOUCH_SEARCH_MM if reach is None else reach
    vs, band = arr.vz_sorted, TOUCH_BAND_MM
    step = band * (1.0 + 1e-9)                    # strictly clear after rounding; each step moves past a vertex
    out = []
    lo = float(h)
    while True:                                   # down: below the lowest vertex near the cut
        a, b = np.searchsorted(vs, lo - band, side="right"), np.searchsorted(vs, lo + band, side="left")
        if b <= a:
            break
        lo = float(vs[a]) - step
        if h - lo > reach:
            lo = None
            break
    if lo is not None:
        out.append(lo)
    hi = float(h)
    while True:                                   # up: above the highest vertex near the cut
        a, b = np.searchsorted(vs, hi - band, side="right"), np.searchsorted(vs, hi + band, side="left")
        if b <= a:
            break
        hi = float(vs[b - 1]) + step
        if hi - h > reach:
            hi = None
            break
    if hi is not None:
        out.append(hi)
    return tuple(out) if out else (float(h),)


#: two clear cuts this close to the same distance from a touching plane are a tie (mm; float noise of v ± band)
_TIE_MM = 1e-12


def plane_cuts(arr: MeshArrays, h: float, touched: Optional[bool] = None, faced: Optional[bool] = None) -> tuple:
    """Where the plane at `h` is cut (1.7a A1): ``(h,)`` when the mesh does not touch it (`touching_planes`; `touched`
    = that answer when known); else the nearer of
    `touch_cuts`; both when they are equally near (a vertex exactly on the plane) — `section_planes` then keeps,
    piece by piece, the side with more section area (`_larger_side`).

    1.7a A12 (row AA): a plane lying on flat faces (`on_faces`; ``faced`` = that answer when known) is cut a hair
    below and a hair above the faces, both (`touch_cuts` within `FACE_SEARCH_MM`), never on them: cut on the faces it
    showed nothing for a part's top face and a mixed or doubled outline where the faces of a step lay within 0.1 µm."""
    if faced if faced is not None else on_faces(arr, np.array([h]))[0]:
        return touch_cuts(arr, h, FACE_SEARCH_MM)
    if not (touching_planes(arr, np.array([h]))[0] if touched is None else touched):
        return (float(h),)
    cs = touch_cuts(arr, h)
    if len(cs) == 2:
        dl, du = h - cs[0], cs[1] - h
        if abs(dl - du) > _TIE_MM:
            return (cs[0],) if dl < du else (cs[1],)
    return cs


def _cut_polygons(seg: np.ndarray, fidx, normals: np.ndarray, min_trace_mm: float, engine: str) -> tuple:
    """One cut's polygons, as every plane is assembled: (polygons, n_prefiltered, prefiltered_area, plane stats,
    dropped polygons, lost contours)."""
    n_pre, a_pre = 0, 0.0
    pst: dict = {}
    gone: list = []
    lost: list = []
    if len(seg) == 0:
        polys = []
    elif engine == "fast":
        try:
            polys, n_pre, a_pre = _fast_polygons(seg, np.asarray(fidx), normals, min_trace_mm, pst, gone, lost)
        except Exception as exc:          # never fatal: fall back to the reference path
            log.warning("fast section failed (%s); using trimesh.load_path", exc)
            polys, n_pre, a_pre = _reference_polygons(seg), 0, 0.0
    else:
        polys = _reference_polygons(seg)
    return polys, n_pre, a_pre, pst, gone, lost


def _larger_side(gots: list, cs: tuple) -> tuple:
    """The section of a plane cut a hair below and a hair above (`plane_cuts`): piece by piece — the pieces of the two
    cuts that overlap make one piece — the side with more section area (below on a tie; 1.7a A1's tie rule, kept per
    piece by A12 so two parts that meet the plane from opposite sides both keep their layer).  A part's top or bottom
    face on the plane: the side where the part is.  A step: the larger of its two outlines.  Returns (the
    `_cut_polygons` result, the cut): one side's whole result when it wins every piece (its stats as they are), else
    the winning pieces of both with the stats of the side with more area and the cut ``cs``."""
    P, Q = gots[0][0], gots[1][0]
    aP, aQ = [p.area for p in P], [q.area for q in Q]
    parent = list(range(len(P) + len(Q)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, p in enumerate(P):
        for j, q in enumerate(Q):
            if p.intersects(q):
                parent[root(i)] = root(len(P) + j)
    tot: dict = {}
    for i in range(len(P) + len(Q)):
        t = tot.setdefault(root(i), [0.0, 0.0])
        if i < len(P):
            t[0] += aP[i]
        else:
            t[1] += aQ[i - len(P)]
    win = {r: 1 if t[1] > t[0] else 0 for r, t in tot.items()}
    keepP = [p for i, p in enumerate(P) if win[root(i)] == 0]
    keepQ = [q for j, q in enumerate(Q) if win[root(len(P) + j)] == 1]
    more = 1 if sum(aQ) > sum(aP) else 0
    if not keepQ or not keepP:
        side = 0 if not keepQ else 1
        return gots[side], cs[side]
    polys, n_pre, a_pre, pst, gone, lost = gots[more]
    return (keepP + keepQ, n_pre, a_pre, pst, gone, lost), tuple(cs)


def section_planes(arr: MeshArrays, heights, start: int, min_trace_mm: float, engine: str = "fast",
                   mesh: Optional[trimesh.Trimesh] = None, stop=None,
                   each=None) -> list[tuple[list[Polygon], int, dict]]:
    """Per-plane core of `section_polygons` (shared by the serial path and the worker processes).

    Returns one ``(kept_polygons_canonical, n_dropped, record)`` per height; ``record`` holds this plane's
    statistics (``kept``, ``dropped_area``, ``prefiltered``, ``holes``, ``hole_area`` and, fast engine,
    ``open`` / ``layer_open``) for `accumulate_plane_stats`, which adds them plane by plane in plane order —
    so a chunked or parallel run sums the floats in exactly the serial order (bit-identical stats).
    ``start`` = global index of heights[0].  ``each(index, result)`` is called after every plane (it may
    raise to stop); ``stop()`` → True ends the chunk early (a worker's cancel flag) — the planes not done
    are simply not returned.  The "trimesh" engine needs ``mesh`` (it calls `mesh_multiplane`)."""
    heights = np.asarray(heights, dtype=float)
    out: list[tuple[list[Polygon], int, dict]] = []
    if len(heights) == 0:
        return out
    for c0 in range(0, len(heights), _CHUNK):
        if stop is not None and stop():
            return out
        hs = heights[c0:c0 + _CHUNK]
        cuts = [plane_cuts(arr, h, t, f) if (t or f) else (float(h),)
                for h, t, f in zip(hs, touching_planes(arr, hs), on_faces(arr, hs))]
        flat = np.array([c for cs in cuts for c in cs], dtype=float)
        if engine == "trimesh":
            lines, _, faces = trimesh.intersections.mesh_multiplane(
                mesh, plane_origin=[0.0, 0.0, 0.0], plane_normal=[0.0, 0.0, 1.0], heights=flat)
        else:
            lines, faces = _plane_segments(arr, arr.vz, arr.zmin, arr.zmax, flat)
        pos = 0
        for h, cs in zip(hs, cuts):
            if stop is not None and stop():
                return out
            gots = [_cut_polygons(np.asarray(lines[pos + j], dtype=float), faces[pos + j], arr.normals,
                                  min_trace_mm, engine) for j in range(len(cs))]
            if len(gots) == 1:                     # one cut; two for a tie or a plane on flat faces (`plane_cuts`)
                best, cut = gots[0], cs[0]
            else:
                best, cut = _larger_side(gots, cs)
            polys, n_pre, a_pre, pst, gone, lost = best
            filled: list = []
            polys, n_holes, a_holes = close_subtrace_holes(polys, min_trace_mm, filled)
            kept, dropped, a_drop = _filter_subtrace(polys, min_trace_mm, gone)
            rec = {"kept": float(sum(p.area for p in kept)), "dropped_area": a_drop + a_pre, "prefiltered": n_pre,
                   "holes": n_holes, "hole_area": a_holes, "dropped_polys": gone, "filled_holes": filled}
            if "open_contours" in pst:
                rec["open"] = pst["open_contours"]
                rec["layer_open"] = pst["layers_with_open_contours"]
            if lost:                               # v1.1: prefiltered loops not rebuilt (area, x, y) — flagged
                rec["lost_contours"] = lost
            if cut != float(h):                    # 1.7a A1: where a touching plane was cut instead (A12: both)
                rec["touch_cut"] = cut
            pos += len(cs)
            out.append((_canonical(kept), dropped + n_pre, rec))
            if each is not None:
                each(start + len(out) - 1, out[-1])
    return out


def init_plane_stats(st: dict) -> dict:
    for key in ("kept_area_mm2", "dropped_area_mm2", "closed_subtrace_hole_area_mm2"):
        st.setdefault(key, 0.0)
    st.setdefault("prefiltered", 0)
    st.setdefault("closed_subtrace_holes", 0)
    return st


def accumulate_plane_stats(st: dict, rec: dict, plane: int) -> None:
    """Add one plane's record to `st` (same keys, same order of float additions as v0.2)."""
    if "open" in rec:
        st["open_contours"] = st.get("open_contours", 0) + rec["open"]
        st["layers_with_open_contours"] = st.get("layers_with_open_contours", 0) + rec["layer_open"]
        if rec["open"] > 0 and "first_open_plane" not in st:
            st["first_open_plane"] = plane
    st["closed_subtrace_holes"] += rec["holes"]
    st["closed_subtrace_hole_area_mm2"] += rec["hole_area"]
    st["kept_area_mm2"] += rec["kept"]
    st["dropped_area_mm2"] += rec["dropped_area"]
    st["prefiltered"] += rec["prefiltered"]


def section_polygons(mesh: trimesh.Trimesh, heights, *, min_trace_mm: float = 0.0, engine: str = "fast",
                     stats: Optional[dict] = None, on_plane=None, workers: int = 1,
                     pool=None, records: Optional[list] = None) -> list[tuple[list[Polygon], int]]:
    """Cross sections of `mesh` at absolute z `heights` (mm).

    Returns one ``(kept_polygons, n_dropped_subtrace)`` per height.  ``min_trace_mm = 0`` keeps every
    contour and every hole (used by `slicer.scale`).  Holes narrower than min trace are filled
    (`close_subtrace_holes`, printed over) before the contour filter.  `stats` (optional dict)
    accumulates ``kept_area_mm2``, ``dropped_area_mm2``, ``prefiltered`` (fast engine),
    ``closed_subtrace_holes`` / ``closed_subtrace_hole_area_mm2``, ``open_contours``,
    ``layers_with_open_contours`` and ``first_open_plane`` (fast engine: contours with a dangling end,
    i.e. an open mesh; plane index = k when called from `slice_mesh`).

    v0.3: ``on_plane(done, total, index, polygons)`` after every plane (serial) or every finished chunk of
    planes (parallel); it may raise (`progress.Cancelled`) to stop.  ``pool`` = a `parallel.LazyPool`
    started for THIS mesh (its arrays are used), or ``workers > 1`` for a temporary one: the planes start
    serially and the rest goes to the pool when `parallel.should_go_parallel` says so (fast engine only).
    The result and `stats` are identical to the serial run.
    """
    from .parallel import LazyPool, parallel_sections, should_go_parallel
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; choose from {ENGINES}")
    heights = np.asarray(heights, dtype=float)
    if len(heights) == 0 or len(mesh.faces) == 0:
        return [([], 0) for _ in heights]
    own = None
    if pool is None and workers > 1 and engine == "fast":
        pool = own = LazyPool(workers, MeshArrays.of(mesh))
    if pool is not None and pool.arrays is not None and len(pool.arrays.faces) == len(mesh.faces) \
            and len(pool.arrays.vertices) == len(mesh.vertices):
        arr = pool.arrays
    else:
        arr, pool = MeshArrays.of(mesh), None
    st = init_plane_stats(stats if stats is not None else {})
    n = len(heights)
    planes: list = []
    t0 = time.perf_counter()
    go = [False]

    def each(i: int, res) -> None:
        planes.append(res)
        if on_plane is not None:
            on_plane(i + 1, n, i, res[0])
        if engine == "fast" and pool is not None and should_go_parallel(pool, i + 1, n, time.perf_counter() - t0):
            go[0] = True

    try:
        section_planes(arr, heights, 0, min_trace_mm, engine, mesh=mesh, each=each, stop=lambda: go[0])
        while len(planes) < n:                     # the rest goes to the pool (or on serially if it fails)
            wp = pool.get() if pool is not None else None
            done0 = len(planes)
            if wp is not None:
                pool.used_by.append("slice")
                cb = None if on_plane is None else (lambda d, idx, polys: on_plane(done0 + d, n, idx, polys))
                planes += parallel_sections(arr, heights[done0:], min_trace_mm, wp, start=done0, on_chunk=cb,
                                            s_per_layer=(time.perf_counter() - t0) / max(1, done0))
            else:
                go[0] = False
                pool = None
                section_planes(arr, heights[done0:], done0, min_trace_mm, engine, mesh=mesh, each=each,
                               stop=lambda: go[0])
    finally:
        if own is not None:
            own.close(wait=False)
    out: list[tuple[list[Polygon], int]] = []
    for i, (kept, dropped, rec) in enumerate(planes):
        accumulate_plane_stats(st, rec, i)
        out.append((kept, dropped))
        if records is not None:                    # v0.4.2: per-plane records (dropped polygons and areas)
            records.append(rec)
    return out


# --------------------------------------------------------------------------- #
# slicing
# --------------------------------------------------------------------------- #
F32_EPS = float(np.finfo(np.float32).eps)   # 2⁻²³ ≈ 1.19e-7: STL stores every vertex as float32
Z_TOL_MIN_LAYERS = 1e-3     # [ASSUMED] (ours, v0.3 fix P-F1): 2 nm at 2 µm layers — the floor of the z tolerance
Z_TOL_MAX_LAYERS = 0.05     # [ASSUMED]: never more than 5 % of a layer, whatever the coordinates
Z_TOL_ULPS = 2.0            # [ASSUMED]: 2 × float32 eps × |z| covers the rounding of two stored values


def z_tolerance_layers(dz_mm: float, z_magnitude_mm: float = 0.0) -> float:
    """Tolerance, in layers, for "exactly on a layer boundary" (v0.3 fix P-F1, blind 3.2).

    STL vertices are float32: a face top designed at 0.2 mm is stored as 0.20000000298 mm, a 6.2 mm height as
    6.19999981 mm.  The rounding is relative to the coordinate AS STORED, so the tolerance is
    Z_TOL_ULPS × F32_EPS × `z_magnitude_mm` (the largest |z| of the file, times the scale applied to it), with a floor
    of Z_TOL_MIN_LAYERS (1e-3 layer) and a cap of Z_TOL_MAX_LAYERS.  Used by the layer count (`layer_heights`) and by
    the face → layer mapping of `pipeline.SliceResult.layer_status`.  [ASSUMED] rule (ours)."""
    t = Z_TOL_ULPS * F32_EPS * abs(float(z_magnitude_mm)) / dz_mm if dz_mm > 0 else 0.0
    return float(min(Z_TOL_MAX_LAYERS, max(Z_TOL_MIN_LAYERS, t)))


def layer_heights(z0: float, z1: float, dz: float, tol_layers: float = Z_TOL_MIN_LAYERS) -> np.ndarray:
    """Mid-layer sample heights z0 + (k+0.5)·dz for every layer that fits.
    A layer that misses by < `tol_layers` of a layer height (float32 rounding of the mesh bounds — see
    `z_tolerance_layers`; v0.2 used 1e-6, which dropped the top layer of a 6.2 mm STL) still fits."""
    n = int(np.floor((z1 - z0) / dz + tol_layers))
    return z0 + (np.arange(n) + 0.5) * dz


def slice_mesh(mesh: trimesh.Trimesh, profile: ProcessProfile,
               layer_height_mm: Optional[float] = None, z0: Optional[float] = None,
               z1: Optional[float] = None, n_layers: Optional[int] = None, *,
               engine: str = "fast", stats: Optional[dict] = None, on_layer=None, workers: int = 1,
               pool=None, tol_layers: Optional[float] = None) -> list[SliceLayer]:
    """Slice `mesh` into mid-layer cross sections.

    Parameters
    ----------
    layer_height_mm : defaults to `profile.layer_height_mm`.  If `n_layers` is
        given instead, dz = (z1 - z0) / n_layers.
    z0, z1 : build range; default = mesh z-bounds.
    engine : "fast" (default) or "trimesh" (v0.1 reference) — identical polygons, see module doc.
    stats : optional dict filled by `section_polygons` (kept / dropped area, open contours).
    on_layer, workers, pool : v0.3 progress hook ``on_layer(done, total, k, polygons)`` and process
        parallelism — see `section_polygons`; the layers are identical for any `workers`.
    tol_layers : layer-count tolerance (`z_tolerance_layers`); default from this mesh's own z range.
    Returns one SliceLayer per plane (k = 0 at the substrate), including empty
    layers (no polygons) so k stays a global, gap-free index.  Polygons whose
    minimum width is below `profile.min_trace_mm` are dropped and counted in
    `SliceLayer.dropped_subtrace`.  Raises ValueError for an empty build range
    (zero-height mesh) — `pipeline.slice_mesh_obj` turns that into a note.
    """
    lo, hi = mesh.bounds
    z0 = float(lo[2]) if z0 is None else float(z0)
    z1 = float(hi[2]) if z1 is None else float(z1)
    if z1 <= z0:
        raise ValueError(f"empty build range z0={z0} z1={z1}")
    if n_layers is not None:
        if n_layers <= 0:
            raise ValueError("n_layers must be > 0")
        dz = (z1 - z0) / n_layers
    else:
        dz = float(layer_height_mm if layer_height_mm is not None else profile.layer_height_mm)
    if dz <= 0:
        raise ValueError("layer height must be > 0")
    if tol_layers is None:
        tol_layers = z_tolerance_layers(dz, max(abs(z0), abs(z1)))
    heights = layer_heights(z0, z1, dz, tol_layers)
    if n_layers is not None:
        heights = z0 + (np.arange(n_layers) + 0.5) * dz
    if len(heights) == 0:
        return []
    recs: list = []
    secs = section_polygons(mesh, heights, min_trace_mm=float(profile.min_trace_mm), engine=engine,
                            stats=stats, on_plane=on_layer, workers=workers, pool=pool, records=recs)
    if len(recs) != len(secs):
        recs = [{} for _ in secs]
    layers = [SliceLayer(k=k, z_mm=float(z), polygons=kept, dropped_subtrace=dropped,
                         dropped_polygons=list(rec.get("dropped_polys") or []),
                         dropped_area_mm2=float(rec.get("dropped_area", 0.0)),
                         filled_holes=list(rec.get("filled_holes") or []))
              for k, (z, (kept, dropped), rec) in enumerate(zip(heights, secs, recs))]
    for L, rec in zip(layers, recs):              # v1.1: where the loops the fast engine could not rebuild are
        if rec.get("lost_contours"):
            L.lost_contours = list(rec["lost_contours"])
    apply_subtrace_rings(layers, float(profile.min_trace_mm), stats)
    n_poly = sum(len(L.polygons) for L in layers)
    n_drop = sum(L.dropped_subtrace for L in layers)
    log.info("sliced %d layers (dz=%.4f mm, engine=%s): %d polygons kept, %d sub-trace dropped",
             len(layers), dz, engine, n_poly, n_drop)
    return layers


def close_subtrace_holes(polys: list[Polygon], min_trace: float,
                         closed_out: Optional[list] = None) -> tuple[list[Polygon], int, float]:
    """Fill every hole narrower than min trace (fix round A5, [ASSUMED]): a trace min_trace wide cannot
    keep such a hole open, so it is printed over instead of drawing its own hole outline on every layer.
    Same width test as the contour filter (hole MRR short side < t, or erosion by t/2 leaves nothing).
    Returns (polygons, n_holes_closed, closed_hole_area_mm2); v0.6: the filled holes are appended to `closed_out`
    (the gap check of `slicer.widen`).  1.8 (F1): rings round an island are the stack's business —
    `close_subtrace_rings`, which needs the whole stack to tell one body from two."""
    if min_trace <= 0:
        return polys, 0, 0.0
    out: list[Polygon] = []
    n, area = 0, 0.0
    for p in polys:
        if not p.interiors:
            out.append(p)
            continue
        keep = []
        for ring in p.interiors:
            h = Polygon(ring)
            if h.area <= 0 or polygon_min_width(h) < min_trace or is_thinner_than(h, min_trace):
                n += 1
                area += abs(h.area)
                if closed_out is not None and h.area > 0:
                    closed_out.append(h)
            else:
                keep.append(ring)
        out.append(p if len(keep) == len(p.interiors) else orient(Polygon(p.exterior, keep), sign=1.0))
    return out, n, area


def _polygon_bodies(layers: list) -> dict:
    """{(k, i): body id} for polygon i of layer k (`layers` = lists of polygons, k = list index): polygons of neighbouring
    layers that overlap with positive area are one body — the rule of `optimize.skeleton.section_bodies` and
    `slicer.classify._bodies` (the island graph's plain overlap, MORPH_AGREEMENT: identical), on the slicer's polygons;
    tested as `classify._bodies` does (intersecting and not only touching), without computing the overlap."""
    base, n = [], 0
    for ps in layers:
        base.append(n)
        n += len(ps)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(len(layers) - 1):
        lo, hi = layers[k], layers[k + 1]
        if not lo or not hi:
            continue
        lo_a, hi_a = np.array(lo, dtype=object), np.array(hi, dtype=object)
        a, b = shapely.STRtree(lo_a).query(hi_a, predicate="intersects")
        if not len(a):
            continue
        touch = shapely.touches(hi_a[a], lo_a[b])  # touching only: no area in common (as `classify._bodies`)
        for ia, ib, t_ in zip(a.tolist(), b.tolist(), touch.tolist()):
            if not t_:
                ra, rb = find(base[k + 1] + ia), find(base[k] + ib)
                if ra != rb:
                    parent[ra] = rb
    return {(k, i): find(base[k] + i) for k, ps in enumerate(layers) for i in range(len(ps))}


def apply_subtrace_rings(layers: list, min_trace: float, stats: Optional[dict] = None) -> int:
    """`close_subtrace_rings` on a list of SliceLayers (k gap-free, in order), in place: the joined polygons (canonical
    order), the printed-over rings added to `filled_holes`, the counts added to `stats`.  Returns how many rings."""
    if min_trace <= 0 or not layers:
        return 0
    got = close_subtrace_rings([list(L.polygons) for L in layers], min_trace)
    if got is None:
        return 0
    polys, gaps, n, area = got
    for L, ps, g in zip(layers, polys, gaps):
        if g:
            L.polygons = _canonical(ps)
            L.filled_holes = list(L.filled_holes or []) + list(g)
    if stats is not None:
        stats["closed_subtrace_holes"] = stats.get("closed_subtrace_holes", 0) + n
        stats["closed_subtrace_hole_area_mm2"] = stats.get("closed_subtrace_hole_area_mm2", 0.0) + area
    return n


def close_subtrace_rings(layers: list, min_trace: float) -> Optional[tuple[list, list, int, float]]:
    """The ring rule over a stack (1.8 F1, design rule; triage item 2; `docs/v1.8/CLOSINGS.md`): `layers` = each layer's
    polygons (after the hole rule and the min-trace filter).  A hole with islands in it whose gap — the hole less the
    islands — is narrower than one trace is printed over and the islands join the part round them, ONLY when every
    island directly in it is the same body as that part (`_polygon_bodies`: connected through the model's layers, as
    the V rising from a cavity floor is).  A ring between two bodies (a ball in its socket, a pin in its bore) is left
    as drawn: nothing is printed over, nothing joins — the slicer never closes a gap between two separate bodies.
    Returns None when no layer has such a ring of one body (every layer unchanged), else (polygons per layer, the
    printed-over gaps per layer, how many, their area mm²).  The bodies are worked out only when some layer has a
    ring narrower than one trace at all."""
    cand: list = []
    for k, ps in enumerate(layers):
        hit: list = []

        def seen(i, d, hit=hit) -> bool:          # a ring narrower than one trace exists here: note it, change nothing
            hit.append(i)
            return False
        _close_subtrace_rings(ps, min_trace, None, 0, 0.0, allow=seen)
        if hit:
            cand.append(k)
    if not cand:
        return None
    body = _polygon_bodies(layers)
    out, gaps_out, n, area, changed = list(layers), [[] for _ in layers], 0, 0.0, False
    for k in cand:
        got: list = []
        new, n, area = _close_subtrace_rings(layers[k], min_trace, got, n, area,
                                             allow=lambda i, d, k=k: all(body[(k, j)] == body[(k, i)] for j in d))
        if got:
            out[k], gaps_out[k], changed = new, got, True
    return (out, gaps_out, n, area) if changed else None


def _close_subtrace_rings(polys: list[Polygon], min_trace: float, closed_out: Optional[list], n: int,
                          area: float, allow=None) -> tuple[list[Polygon], int, float]:
    """The ring rule (1.8, design rule, `docs/v1.8/CLOSINGS.md`; calculus §4, triage item 2): a hole with islands in it (other
    polygons of the layer lying inside it) is measured by its gap — the hole less the islands — not by its whole
    outline.  When an erosion by t / 2 leaves nothing of that gap (`is_thinner_than`, the test the hole rule uses), no
    trace keeps the ring open either: it is printed over like any other gap narrower than a trace — the hole is
    filled and the islands directly inside it join the polygon (their own holes kept).  The filled gap (not the whole
    hole) goes to `closed_out`.  A layer with no such ring comes back unchanged (the same list).
    ``allow(i, direct)`` (`close_subtrace_rings`) decides whether the ring of polygon i round the islands `direct`
    (indices of `polys`) may be printed over; a ring it refuses is left as drawn."""
    if len(polys) < 2:
        return polys, n, area
    owner = [i for i, p in enumerate(polys) for _ in p.interiors]
    if not owner:
        return polys, n, area
    holes = shapely.polygons([r for p in polys for r in p.interiors])
    tree = shapely.STRtree(polys)
    src, dst = tree.query(holes, predicate="contains")          # (hole, polygon inside it), all holes at once
    has = {}
    for a, b in zip(src.tolist(), dst.tolist()):
        if b != owner[a]:
            has.setdefault(owner[a], set()).add(a)
    if not has:
        return polys, n, area
    geo = list(polys)                          # current geometry of each polygon (index of `polys`)
    gone: set = set()
    changed = False
    for i in sorted(has, key=lambda j: (polys[j].area, j)):     # islands before the parts round them
        p = geo[i]
        if i in gone:
            continue
        joins, gaps = [], []
        for a in sorted(has[i]):
            h = holes[a]
            inside = [int(j) for j in tree.query(h, predicate="contains") if int(j) != i and int(j) not in gone]
            if not inside:
                continue
            outs = [Polygon(geo[j].exterior) for j in inside]
            direct = [j for j, o in zip(inside, outs) if not any(o2.contains(o) for j2, o2 in zip(inside, outs)
                                                               if j2 != j)]
            gap = h.difference(shapely.union_all([Polygon(geo[j].exterior) for j in direct]))
            if gap.is_empty or not is_thinner_than(gap, min_trace):
                continue
            if allow is not None and not allow(i, direct):
                continue
            joins.extend(direct)
            gaps.append(gap)
        if not joins:
            continue
        merged = shapely.union_all([p] + gaps + [geo[j] for j in joins])      # the islands' own holes stay
        if merged.geom_type != "Polygon":      # (cannot happen for islands inside the hole; kept as it was if it does)
            continue
        geo[i] = orient(merged, sign=1.0)
        gone.update(joins)
        changed = True
        for gap in gaps:
            n += 1
            area += abs(gap.area)
            if closed_out is not None and gap.area > 0:
                closed_out.extend(q for q in shapely.get_parts(gap) if q.geom_type == "Polygon" and q.area > 0)
    if not changed:
        return polys, n, area
    return [geo[i] for i in range(len(polys)) if i not in gone], n, area


def _filter_subtrace(polys: list[Polygon], min_trace: float,
                     dropped_out: Optional[list] = None) -> tuple[list[Polygon], int, float]:
    """Drop polygons thinner than min_trace.  Cheap MRR test first, erosion
    test second (only when the MRR says it might be wide enough).
    Returns (kept, n_dropped, dropped_area_mm2); v0.4.2: the dropped polygons are appended to `dropped_out`."""
    if min_trace <= 0:
        return polys, 0, 0.0
    kept: list[Polygon] = []
    dropped = 0
    area = 0.0
    for p in polys:
        if polygon_min_width(p) < min_trace or is_thinner_than(p, min_trace):
            dropped += 1
            area += p.area
            if dropped_out is not None:
                dropped_out.append(p)
        else:
            kept.append(p)
    return kept, dropped, area


def layer_summary(layers: list[SliceLayer]) -> dict:
    """Quick stats for logs / UI."""
    n = len(layers)
    counts = [len(L.polygons) for L in layers]
    return {
        "n_layers": n,
        "n_empty": sum(1 for c in counts if c == 0),
        "polygons_total": int(sum(counts)),
        "polygons_max_per_layer": int(max(counts)) if counts else 0,
        "dropped_subtrace": int(sum(L.dropped_subtrace for L in layers)),
        "z_range_mm": (layers[0].z_mm, layers[-1].z_mm) if layers else (0.0, 0.0),
    }
