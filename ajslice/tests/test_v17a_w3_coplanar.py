"""1.7a A12: a slice plane lying on
flat faces of the mesh.

A layer k is cut at its mid-height (k + ½)·h; a flat face exactly there is a part's top, a part's bottom or a step.  Cut
on the faces, the plane showed nothing for a part's top face (A1 pinned it for a box), and where the faces' vertices
lay within 0.1 µm of the plane with no clear height (a part rebuilt from its layers and cut again: A4's trace, 63,368
µm² against about 38,000 µm² 0.2 µm either side) an outline that is neither side's.  Such a plane is now cut a hair
below and a hair above the faces and, piece by piece, the side with more section area is kept: a top or bottom face
gives the part's outline, a step the larger of its two outlines, and two parts meeting the plane from opposite sides
both keep their layer.

Every mesh here is built in the test (no fixture files); every number is (ours).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from ajslice.slicer import slice as sl

U = 1e-3                                       # µm → mm
DZ = 2 * U                                     # preset 300's layer
H = 65 * U                                     # a mid-layer plane at 2 µm layers


def _area(polys):
    return sum(p.area for p in polys)


def _sec(mesh, z, engine="fast"):
    return sl.section_polygons(mesh, [z], engine=engine)[0][0]


def _ring_step(wider_up: bool, jitter_nm: float = 0.0, seed: int = 0):
    """Two annuli unioned into one solid, a step at z = H: below r 60–130 µm, above r 62–128 µm (or the other way
    round).  The step's vertices are moved up to ``jitter_nm`` off the plane at random (a part rebuilt from its
    layers and turned: every vertex within 0.1 µm, none clear), then stored as float32 as an STL stores them."""
    lo_r, hi_r = ((62, 128), (60, 130)) if wider_up else ((60, 130), (62, 128))
    a = trimesh.creation.annulus(r_min=lo_r[0] * U, r_max=lo_r[1] * U, height=40 * U, sections=480)
    a.apply_translation([0, 0, H - 20 * U])
    b = trimesh.creation.annulus(r_min=hi_r[0] * U, r_max=hi_r[1] * U, height=40 * U, sections=480)
    b.apply_translation([0, 0, H + 20 * U])
    m = a.union(b)
    v = m.vertices.copy()
    if jitter_nm:
        on = np.abs(v[:, 2] - H) < 1e-6
        v[on, 2] += np.random.default_rng(seed).uniform(-jitter_nm, jitter_nm, on.sum()) * 1e-6
    return trimesh.Trimesh(v.astype(np.float32).astype(np.float64), m.faces, process=True)


@pytest.mark.parametrize("engine", ["fast", "trimesh"])
@pytest.mark.parametrize("face", ["top", "bottom"])
def test_a_part_face_on_the_plane_gives_the_part_outline(face, engine):
    z0, z1 = (H - 40 * U, H) if face == "top" else (H, H + 40 * U)
    box = trimesh.creation.box(bounds=[[0, 0, z0], [100 * U, 100 * U, z1]])
    assert sl.on_faces(sl.MeshArrays.of(box), [H])[0]
    got = _sec(box, H, engine)
    assert len(got) == 1 and abs(got[0].area - (100 * U) ** 2) < 1e-9


def test_a_part_top_on_a_mid_layer_plane_keeps_its_layer():
    """A1's case in a whole slice: part A's top (65 µm) lies on layer 32's plane beside a taller part B.  Before, layer
    32 showed B only."""
    a = trimesh.creation.box(bounds=[[0, 0, 0], [100 * U, 100 * U, H]])
    b = trimesh.creation.box(bounds=[[200 * U, 0, 0], [250 * U, 100 * U, 90 * U]])
    m = trimesh.util.concatenate([a, b])
    hs = sl.layer_heights(0.0, float(m.bounds[1, 2]), DZ)
    k = int(np.argmin(np.abs(hs - H)))
    assert abs(hs[k] - H) < 1e-12
    secs = sl.section_polygons(m, hs)
    assert sorted(round(p.area / U ** 2) for p in secs[k][0]) == [5000, 10000]
    assert sorted(round(p.area / U ** 2) for p in secs[k - 1][0]) == [5000, 10000]
    assert [round(p.area / U ** 2) for p in secs[k + 1][0]] == [5000]


def test_two_parts_meeting_the_plane_from_opposite_sides_both_keep_their_layer():
    a = trimesh.creation.box(bounds=[[0, 0, H - 40 * U], [100 * U, 100 * U, H]])            # its top on the plane
    b = trimesh.creation.box(bounds=[[200 * U, 0, H], [250 * U, 100 * U, H + 40 * U]])      # its bottom on the plane
    got = _sec(trimesh.util.concatenate([a, b]), H)
    assert sorted(round(p.area / U ** 2) for p in got) == [5000, 10000]


# 2026-11-24, at the release (the nightly run: test_eiffel.py): `on_faces` is true only for a flat face ON the plane
# (`FACE_ON_MM`, 2 nm), no longer for one within 0.1 µm of it — that band fired on 18 of 375 planes of the Eiffel tower,
# none of them on a face.  So the step's cases here are the faces on the plane (0 nm) and within the tangent rule's
# band (10 nm, `TOUCH_BAND_MM`); the cases at 50 and 95 nm are the part of row AA left open, recorded below.
@pytest.mark.parametrize("jitter_nm", [0.0, 10.0])
@pytest.mark.parametrize("wider_up", [False, True])
def test_a_step_on_the_plane_gives_the_larger_outline_of_the_solid(wider_up, jitter_nm):
    """The section 0.2 µm below and above is the solid's on each side; the plane's is the larger of the two, never a
    mix."""
    m = _ring_step(wider_up, jitter_nm)
    below, above = _area(_sec(m, H - 0.2 * U)), _area(_sec(m, H + 0.2 * U))
    assert abs(below - above) > 0.03 * max(below, above)                 # the two sides do differ (ours: ~6 %)
    got = _sec(m, H)
    assert len(got) == 1 and len(got[0].interiors) == 1
    assert abs(_area(got) - max(below, above)) < 1e-4 * max(below, above)


@pytest.mark.xfail(strict=True, reason="row AA, left open at the 1.7.1 release: a step whose face vertices lie up to "
                                       "95 nm off the plane on both sides (a part rebuilt from its layers) is cut at "
                                       "the plane and gives a mix of the two sides (ours: 32 to 34 polygons, 39,394 "
                                       "µm² where the larger side is 41,782)")
@pytest.mark.parametrize("wider_up", [False, True])
def test_open_a_step_jittered_95_nm_about_the_plane_is_still_a_mix(wider_up):
    """The same assertion as the test above, at 95 nm: it fails today (strict: the mark comes off when it is fixed)."""
    m = _ring_step(wider_up, 95.0)
    below, above = _area(_sec(m, H - 0.2 * U)), _area(_sec(m, H + 0.2 * U))
    got = _sec(m, H)
    assert len(got) == 1 and len(got[0].interiors) == 1
    assert abs(_area(got) - max(below, above)) < 1e-4 * max(below, above)


def test_planes_off_the_faces_are_unchanged():
    """Every other plane of the stepped ring is cut as it was: at its own height, the same polygons as a cut at that
    height with the plane test switched off."""
    m = _ring_step(False, 0.0)                    # (2026-11-24: the step's faces on the plane; was jittered 50 nm)
    arr = sl.MeshArrays.of(m)
    hs = sl.layer_heights(float(m.bounds[0, 2]), float(m.bounds[1, 2]), DZ)
    hs = np.append(hs, H)
    faced = sl.on_faces(arr, hs)
    assert faced[-1] and faced.sum() == 1
    rec: list = []
    new = sl.section_polygons(m, hs, records=rec)
    for k in range(len(hs) - 1):
        assert "touch_cut" not in rec[k]
        (cut,) = sl.plane_cuts(arr, hs[k], faced=False)
        assert cut == hs[k]
    assert rec[-1]["touch_cut"] != H


def test_sloped_slivers_near_the_plane_are_no_flat_face():
    """Tiny faces of a curved surface whose three vertices all lie within 0.1 µm of the plane (SYNTH_v160_sphere near its
    pole at preset 300-NMC: 21–23° from horizontal) are no flat face: the plane is cut where it is."""
    v = np.array([[0, 0, H - 50e-6], [1 * U, 0, H - 50e-6], [0.5 * U, 0.25 * U, H + 50e-6],    # tilted ~22°
                  [5 * U, 5 * U, H + 40 * U], [5 * U, -5 * U, H - 40 * U], [-5 * U, 0, H]])
    f = np.array([[0, 1, 2], [3, 4, 5]])
    arr = sl.MeshArrays(v, f, trimesh.triangles.normals(v[f])[0])
    assert 15 < np.degrees(np.arccos(abs(arr.normals[0, 2]))) < 30
    assert not sl.on_faces(arr, [H])[0]
    flat = v.copy()
    flat[2, 2] = H - 50e-6 + 20e-6                                                           # ~2.3°: flat
    arr = sl.MeshArrays(flat, f, trimesh.triangles.normals(flat[f])[0])
    # 2026-11-24 (the release): flat, but 30 to 50 nm under the plane — near it, not on it: cut where it is
    assert not sl.on_faces(arr, [H])[0]
    on = flat.copy()
    on[:3, 2] = H                                                                            # the same face on the plane
    arr = sl.MeshArrays(on, f, trimesh.triangles.normals(on[f])[0])
    assert sl.on_faces(arr, [H])[0]
    on[:3, 2] = H + 1.5e-6                                                                   # 1.5 nm off: still on it
    assert sl.on_faces(sl.MeshArrays(on, f, trimesh.triangles.normals(on[f])[0]), [H])[0]


def test_the_face_search_is_registered():
    from ajslice.assumptions import find
    for name in ("FACE_SEARCH_MM", "FACE_FLAT_DEG", "FACE_ON_MM"):
        a = find(name, "ajslice.slicer.slice")
        assert a is not None and a.value() > 0
    assert sl.FACE_SEARCH_MM > sl.TOUCH_SEARCH_MM and sl.FACE_FLAT_DEG < 21


# --------------------------------------------------------------------------- #
# row AB: a plain slice's second geometry error in `find_thin_walls`
# --------------------------------------------------------------------------- #
def _fail_thin_walls(monkeypatch):
    """`find_thin_walls` raising as it does when GEOS fails and fails again on the 0.1 µm grid (A9's GridRetryFailed)."""
    from ajslice.slicer import widen

    def boom(*a, **k):
        raise widen.GridRetryFailed("TopologyException: side location conflict at 0.1 0.2 — and again on the 0.1 µm "
                                    "grid after making the parts valid: TopologyException: found non-noded "
                                    "intersection")
    monkeypatch.setattr(widen, "find_thin_walls", boom)


def test_a_plain_slice_ends_on_the_defect_and_its_reason_nothing_written(tmp_path, monkeypatch, capsys):
    from ajslice.cli import main
    stl = tmp_path / "SYNTH_box.stl"
    trimesh.creation.box(extents=[0.1, 0.1, 0.04]).export(str(stl))
    monkeypatch.chdir(tmp_path)
    _fail_thin_walls(monkeypatch)
    rc = main(["slice", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
               "--out", "out"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "thin walls of wider sections" in err and "a defect" in err and "side location conflict" in err
    assert "Traceback" not in err and "add -v" not in err
    assert not (tmp_path / "out").exists()                                   # nothing written
    assert sorted(p.name for p in tmp_path.iterdir()) == ["SYNTH_box.stl"]


def test_the_error_stays_a_geometry_error_for_the_optimizer(monkeypatch):
    """The optimizer's design-level catch (A2) reads GEOS errors as "the geometry library failed": still one."""
    import shapely.errors
    from ajslice import pipeline
    _fail_thin_walls(monkeypatch)
    m = trimesh.creation.box(extents=[0.1, 0.1, 0.04])
    with pytest.raises(pipeline.ThinWallGeometryError) as ei:
        pipeline.slice_mesh_obj(m, pipeline.ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2,
                                                                       critical_angle_deg=40), name="SYNTH_box")
    assert isinstance(ei.value, shapely.errors.GEOSException) and isinstance(ei.value, ValueError)
    assert "found non-noded intersection" in str(ei.value)
