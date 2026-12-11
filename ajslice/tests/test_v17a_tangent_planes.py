"""1.7a A1 (row A of FOLLOWUPS_v1.7a): a slice plane that touches the mesh in vertices or along a tangent.

Traced on QA's `rings_round` at 174 µm (ours, 2026-11-21): the flat ring's lowest vertex circle is stored 0.5 nm below
the plane at z = 65 µm.  trimesh counts a vertex within `tol.merge` (1e-8 mm) of a plane as ON it, so every bottom edge
of the ring comes back twice (once from the face outside it, once from the face inside), and the loop assembles into a
filled disc; the disc swallows the other ring's leg as a hole and the two rings are one body.  A plane a few nm off the
vertices is no better: the ring's two circles are closer than the path merge (1e-5 mm) and fuse.  The slicer now cuts
such a plane a hair below or above instead (the nearer height clear of every vertex).

Every mesh here is built in the test (no fixture files); every number is (ours).
"""
from __future__ import annotations

import numpy as np
import pytest
import shapely
import trimesh

from ajslice.model import ProcessProfile
from ajslice.slicer import slice as sl

U = 1e-3                                       # µm → mm
DZ = 2 * U                                     # preset 300's layer


def _torus(R, r, n_major=64, n_minor=32):
    """A closed torus about z at the origin (mm): n_major × n_minor quads; the minor circle has a vertex straight down
    (angle −90°), so the lowest vertices form one circle at z = −r — a tangent plane there touches a ring of vertices."""
    u = np.arange(n_major) * 2 * np.pi / n_major
    v = np.arange(n_minor) * 2 * np.pi / n_minor - np.pi / 2
    uu, vv = np.meshgrid(u, v, indexing="ij")
    rad = R + r * np.cos(vv)
    verts = np.column_stack([(rad * np.cos(uu)).ravel(), (rad * np.sin(uu)).ravel(), (r * np.sin(vv)).ravel()])
    idx = np.arange(n_major * n_minor).reshape(n_major, n_minor)
    a, b = idx, np.roll(idx, -1, axis=0)
    c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
    faces = np.concatenate([np.column_stack([a.ravel(), b.ravel(), c.ravel()]),
                            np.column_stack([a.ravel(), c.ravel(), d.ravel()])])
    return trimesh.Trimesh(verts, faces, process=True)


def _ring_pair(R=65 * U, r=22 * U, dz_a=0.0):
    """QA's `rings_round` drawn again: ring B stands on the plate (hole along y), ring A lies flat through B's hole.
    A's lowest vertex circle is at z = R (= 65 µm, a slice plane at 2 µm layers) + dz_a.  Vertices stored as float32,
    as an STL stores them."""
    B = _torus(R, r)
    B.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    B.apply_translation([0, 0, R + r])
    A = _torus(R, r)
    A.apply_translation([R, 0, R + r + dz_a])
    m = trimesh.util.concatenate([A, B])
    return trimesh.Trimesh(m.vertices.astype(np.float32).astype(np.float64), m.faces, process=True)


def _shell_sections(mesh, h):
    """The oracle: each shell sectioned on its own at the height the whole mesh is cut at (two disjoint shells cannot
    share a polygon); that cut is clear of every vertex, so a shell's own section there is a plain cut."""
    best = None
    for c in sl.plane_cuts(sl.MeshArrays.of(mesh), h):         # two only for a tie: the larger section
        got = [p for s in mesh.split(only_watertight=False) for p in sl.section_polygons(s, [c])[0][0]]
        if best is None or sum(p.area for p in got) > sum(p.area for p in best):
            best = got
    return best


def _sig(polys):
    return sorted((len(p.interiors), round(p.area / U ** 2)) for p in polys)


# --------------------------------------------------------------------------- #
# the plane at the tangent: the right parts, the right holes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dz_nm", [0.0, -0.5, 0.5, -3.0, 3.0, -20.0, 20.0, -100.0, 100.0])
def test_tangent_plane_gives_the_parts_of_each_shell(dz_nm):
    """At z = 65 µm the flat ring A only touches the plane: B's two legs and (at most) a sliver ring of A — never one
    polygon whose hole holds B's leg.  The whole mesh's section has the parts and holes of the shells' own sections."""
    mesh = _ring_pair(dz_a=dz_nm * 1e-6)
    h = 65 * U
    got = sl.section_polygons(mesh, [h])[0][0]
    want = _shell_sections(mesh, h)
    assert len(got) == len(want) and len(got) in (2, 3)
    assert _sig(got) == _sig(want)
    union = shapely.union_all(got)
    assert abs(union.area - sum(p.area for p in got)) < 1e-12        # no two polygons overlap
    legs = [p for p in got if p.area > 1000 * U ** 2]                 # B's legs: ~1,600 µm² each (ours)
    assert len(legs) == 2 and all(not p.interiors for p in legs)


@pytest.mark.parametrize("engine", ["fast", "trimesh"])
def test_both_engines_agree_at_a_touching_plane(engine):
    mesh = _ring_pair(dz_a=-0.5e-6)
    got = sl.section_polygons(mesh, [65 * U], engine=engine)[0][0]
    ref = sl.section_polygons(mesh, [65 * U], engine="fast")[0][0]
    assert _sig(got) == _sig(ref) and len(got) == 3


# --------------------------------------------------------------------------- #
# the body count does not depend on where the planes fall
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("factor", [0.99, 1.0, 1.01, 63 / 65, 67 / 65, 0.7])
def test_two_linked_rings_are_two_bodies_at_every_size(factor):
    """QA: 1 body at 174 µm (native), 2 at 200 µm.  Native ±1 %, and sizes where A's lowest circle lands on another
    plane (63 µm, 67 µm), and QA's 0.7 ×: always 2 bodies."""
    from ajslice.optimize.envelope import label_bodies
    from ajslice.optimize.stack import stack_from_mesh
    mesh = _ring_pair()
    prof = ProcessProfile.from_nozzle(300)
    st = stack_from_mesh(mesh, prof, target_height_mm=float(mesh.extents[2]) * factor)
    assert label_bodies(st)[2] == 2


# --------------------------------------------------------------------------- #
# planes that touch nothing are cut exactly as before
# --------------------------------------------------------------------------- #
def _old_plane(mesh, h, min_trace):
    """The 1.7.0 per-plane path, called directly: one cut at h."""
    arr = sl.MeshArrays.of(mesh)
    lines, faces = sl._plane_segments(arr, arr.vz, arr.zmin, arr.zmax, np.array([h]))
    if len(lines[0]) == 0:
        return []
    polys, _, _ = sl._fast_polygons(np.asarray(lines[0], float), faces[0], arr.normals, min_trace, {}, [], [])
    polys, _, _ = sl.close_subtrace_holes(polys, min_trace, [])
    kept, _, _ = sl._filter_subtrace(polys, min_trace, [])
    return sl._canonical(kept)


def test_planes_clear_of_every_vertex_are_unchanged():
    mesh = _ring_pair()
    hs = sl.layer_heights(0.0, float(mesh.bounds[1, 2]), DZ)
    touched = sl.touching_planes(sl.MeshArrays.of(mesh), hs)
    assert touched.any() and not touched.all()
    new = sl.section_polygons(mesh, hs, min_trace_mm=0.0)
    for k in np.nonzero(~touched)[0]:
        old = _old_plane(mesh, hs[k], 0.0)
        assert len(old) == len(new[k][0])
        assert all(a.equals_exact(b, 0.0) for a, b in zip(old, new[k][0]))


def test_a_touched_plane_is_cut_clear_of_the_vertices():
    mesh = _ring_pair(dz_a=-0.5e-6)
    arr = sl.MeshArrays.of(mesh)
    h = 65 * U
    assert sl.touching_planes(arr, np.array([h]))[0]
    cuts = sl.touch_cuts(arr, h)
    assert len(cuts) == 2 and cuts[0] < h < cuts[1]
    for c in cuts:
        assert np.min(np.abs(arr.vz - c)) >= sl.TOUCH_BAND_MM * (1 - 1e-9)
        assert abs(c - h) <= sl.TOUCH_SEARCH_MM
    (c,) = sl.plane_cuts(arr, h)                                       # the nearer side: away from the ring's vertices
    assert c == min(cuts, key=lambda x: abs(x - h)) and c > h
    rec = []
    sl.section_polygons(mesh, [h, h + DZ], records=rec)
    assert rec[0]["touch_cut"] == c and "touch_cut" not in rec[1]


@pytest.mark.parametrize("face", ["top", "bottom"])
def test_a_flat_face_on_the_plane_is_no_touch(face):
    """A step's top or bottom lying on the plane is no touch; the plane is cut a hair below and above the face and the
    layer shows the box's outline either way.

    Changed 2026-11-24 (1.7a A12, row AA; Mike's D-160 "go ahead and fix, if its a quicker fix"): A1 pinned trimesh's
    on-plane cut here — the bottom face's outline, and NOTHING for the top face (the layer's outline was lost).  The
    box's top face on the plane now gives the box's outline too; the bottom face's outline is as it was."""
    h = 65 * U
    z0, z1 = (h - 40 * U, h) if face == "top" else (h, h + 40 * U)
    box = trimesh.creation.box(bounds=[[0, 0, z0], [100 * U, 100 * U, z1]])
    arr = sl.MeshArrays.of(box)
    assert not sl.touching_planes(arr, [h])[0]
    cs = sl.plane_cuts(arr, h)
    assert len(cs) == 2 and cs[0] < h < cs[1]
    got = sl.section_polygons(box, [h])[0][0]
    old = _old_plane(box, h, 0.0)
    assert len(old) == (1 if face == "bottom" else 0)
    assert len(got) == 1 and abs(got[0].area - (100 * U) ** 2) < 1e-9
    if face == "bottom":
        assert got[0].equals(old[0])                                   # the same square (the old cut had extra corners)


def _pyramid(apex_z, up):
    """A square pyramid, apex at (0, 0, apex_z), base 100 µm square 40 µm above (up) or below it."""
    zb = apex_z + (40 * U if up else -40 * U)
    v = np.array([[0, 0, apex_z], [-50 * U, -50 * U, zb], [50 * U, -50 * U, zb], [50 * U, 50 * U, zb],
                  [-50 * U, 50 * U, zb]])
    f = np.array([[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4], [1, 2, 3], [1, 3, 4]])
    m = trimesh.Trimesh(v, f, process=True)
    m.fix_normals()
    return m


@pytest.mark.parametrize("up", [True, False])
def test_an_apex_exactly_on_the_plane_is_a_tie_kept_in_the_layer(up):
    """A lone vertex exactly on the plane: both clear cuts are equally near; the larger section is kept (the pyramid's
    tip, a hair into it), never one the size of nothing."""
    h = 65 * U
    m = _pyramid(h, up)
    arr = sl.MeshArrays.of(m)
    assert sl.touching_planes(arr, [h])[0] and len(sl.plane_cuts(arr, h)) == 2
    got = sl.section_polygons(m, [h])[0][0]
    assert len(got) == 1 and 0 < got[0].area < (1 * U) ** 2           # a tip a few nm across (ours)
    off = _pyramid(h + 3e-6, up)                                       # 3 nm off: the nearer side, outside the tip
    (c,) = sl.plane_cuts(sl.MeshArrays.of(off), h)
    assert c < h                                                       # away from the tip, above the plane


def test_the_band_is_registered():
    from ajslice.assumptions import find
    for name in ("TOUCH_BAND_MM", "TOUCH_SEARCH_MM"):
        a = find(name, "ajslice.slicer.slice")
        assert a is not None and a.value() > 0
