"""WP-J6 (1.7): the hold check also tries the directions a pair's own geometry gives.

Blind QA of wave 3, L-3: a peg in a blind bore whose axis leans 72° from the plate (azimuth 20°) was read ``locked``
at every size — none of the 66 fixed directions runs along the bore — so the model was treated as articulated. Mike
2026-11-15: a part that can leave in one direction is "separate parts". `optimize.hold` now also tries, for a pair the
66 leave locked, the directions its own two parts give (module doc, step 3b), judged by the same rule.

Only SYNTHETIC geometry: fixtures/synthetic_v170/SYNTH_v170_tilted_bore.stl (made by fixtures/make_links_v170.py, a
copy of QA's M12) and peg-in-bore models built here (`_peg_in_bore`, never written to disk).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "fixtures" / "synthetic_v170"
U = 1e-3                                               # µm → mm
QA_AXIS = (math.cos(math.radians(72)) * math.cos(math.radians(20)),
           math.cos(math.radians(72)) * math.sin(math.radians(20)), math.sin(math.radians(72)))


def _gen():
    spec = importlib.util.spec_from_file_location("make_links_v170", REPO / "fixtures" / "make_links_v170.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_links_v170"] = mod
    spec.loader.exec_module(mod)
    return mod


def _profile(preset: str):
    from ajslice.model import ProcessProfile
    return ProcessProfile.from_nozzle(int(preset) if preset.isdigit() else preset)


def _bodies(mesh, prof, height_um: float):
    """The original's bodies as the optimizer reads them (`candidates.py`: sanitized stack, the joint code's parts)."""
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import sanitize_stack, section_bodies
    from ajslice.optimize.stack import stack_from_mesh
    st = sanitize_stack(stack_from_mesh(mesh, prof, target_height_mm=height_um / 1000.0))
    return _body_sections(st, section_bodies(st.sections))


def _angle(u, v) -> float:
    c = float(np.dot(u, v)) / float(np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _mesh_of(parts_m):
    import trimesh
    whole = parts_m[0]
    for m in parts_m[1:]:
        whole = whole + m
    mm = whole.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def _peg_in_bore(tilt_deg: float, az_deg: float, head: bool):
    """SYNTHETIC: a 360 × 360 × 300 µm block with a blind bore R 60 µm, 200 µm deep, and a peg R 40 µm in it (20 µm
    clear at the bottom), its top end 120 µm out of the block with a cap R 55 µm — built along +z, then the whole pair
    turned `tilt_deg` from the vertical toward azimuth `az_deg` and set on the plate. ``head``: the bore's bottom
    widens into a chamber R 100 µm (80 µm tall) and the peg ends in a head R 80 µm (40 µm tall) inside it, 20 µm clear
    all round — wider than the bore, so the peg cannot leave (locked). Returns (manifolds [peg part, block], axis)."""
    import manifold3d as M

    def cyl(r, z0, z1):
        return M.Manifold.cylinder((z1 - z0) * U, r * U, r * U, 64).translate([0, 0, z0 * U])
    block = M.Manifold.cube([360 * U, 360 * U, 300 * U]).translate([-180 * U, -180 * U, 0])
    block = block - cyl(60, 100, 400)
    peg = cyl(40, 120, 420) + cyl(55, 400, 450)
    if head:
        block = block - cyl(100, 100, 180)
        peg = peg + cyl(80, 120, 160)
    pair = []
    for m in (peg, block):
        pair.append(m.rotate([0, tilt_deg, 0]).rotate([0, 0, az_deg]))
    z0 = min(float(m.bounding_box()[2]) for m in pair)
    pair = [m.translate([0, 0, -z0]) for m in pair]
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    return pair, (math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t))


def _peg_reading(tilt: float, az: float, head: bool, preset: str = "300"):
    """(the pair's record for the peg's part leaving the block, the axis, the hold result)."""
    from ajslice.optimize.hold import hold_check
    parts, axis = _peg_in_bore(tilt, az, head)
    mesh = _mesh_of(parts)
    prof = _profile(preset)
    bodies = _bodies(mesh, prof, float(mesh.extents[2]) * 1000.0)
    assert len(bodies) == 2
    res = hold_check(bodies, float(prof.layer_height_mm))
    vols = [sum(float(s.area) for s in b if s is not None) for b in bodies]
    peg_i = 0 if vols[0] < vols[1] else 1               # the peg's part is the smaller one
    return res.pair(peg_i, 1 - peg_i), axis, res


# --------------------------------------------------------------------------- #
# the fixture: QA's model, and the exact check that the peg leaves along the axis
# --------------------------------------------------------------------------- #
def test_the_fixture_is_qa_s_model_and_the_peg_leaves_along_the_axis():
    """An exact check of our own (manifold3d booleans, not the hold check): moved along the bore's axis in 1 µm steps
    up to 700 µm, part 1 never overlaps part 2 and ends clear of it; moved 8° off the axis it meets part 2."""
    g = _gen()
    name = "SYNTH_v170_tilted_bore"
    assert g.FAMILY[name]["hold"] == "hooked"
    mesh, parts, parts_m, geo = g.build(name)
    assert [round(float(p.volume) / U ** 3) for p in parts] == [33690805, 36621690]     # QA's MANIFEST.json
    d = np.asarray(geo["axis"], dtype=float)
    assert _angle(d, QA_AXIS) < 0.01
    A, B = parts_m
    for s in range(0, 701):
        moved = A.translate([float(v) * s * U for v in d])
        assert float((moved ^ B).volume()) == 0.0, s
    assert float(A.translate([float(v) * 700 * U for v in d]).min_gap(B, 1.0)) > 0.1      # > 100 µm apart
    # 8° off the axis (toward the plate) the peg meets the bore's wall before it is out
    e = np.cross(d, [0.0, 0.0, 1.0])
    e /= np.linalg.norm(e)
    off = math.cos(math.radians(8)) * d + math.sin(math.radians(8)) * np.cross(e, d)
    hit = [s for s in range(0, 301, 5) if float((A.translate([float(v) * s * U for v in off]) ^ B).volume()) > 0]
    assert hit


@pytest.mark.parametrize("preset,height", [("300", 439.13), ("300-LFP", 439.13), ("300", 220.0),
                                           ("300-LFP", 220.0)])
def test_qa_s_tilted_bore_is_not_locked_at_qa_s_sizes(preset, height):
    """QA's four runs: the original's pair reads free (not locked: separate parts) and its way off is the bore's axis
    — the peg's part lifts out along it; the 66 alone still read it locked."""
    import trimesh
    from ajslice.optimize.hold import direction_vector, hold_check, original_holds
    prof = _profile(preset)
    bodies = _bodies(trimesh.load(FIX / "SYNTH_v170_tilted_bore.stl", force="mesh"), prof, height)
    h = float(prof.layer_height_mm)
    old = hold_check(bodies, h, own_directions=False)
    assert old.pairs[(0, 1)]["level"] == "locked"
    res = hold_check(bodies, h)
    vols = [sum(float(s.area) for s in b if s is not None) for b in bodies]
    peg = 0 if vols[0] < vols[1] else 1
    rec = res.pair(peg, 1 - peg)
    assert not original_holds(rec) and rec["level"] == "hooked" and rec["lifts"] == "up", rec
    assert rec["free"] and all(_angle(direction_vector(n), QA_AXIS) < 3.0 for n in rec["free"]), rec["free"]
    tried = res.own_directions[(0, 1)]
    assert 1 <= tried <= 7 + 16


def test_a_design_s_own_check_keeps_the_66():
    """A caller that names its pairs (a design's checks: the hold gate, the joint trials) is read on the 66 as
    before; it may ask for the pair's own directions."""
    import trimesh
    from ajslice.optimize.hold import hold_check
    prof = _profile("300")
    bodies = _bodies(trimesh.load(FIX / "SYNTH_v170_tilted_bore.stl", force="mesh"), prof, 439.13)
    h = float(prof.layer_height_mm)
    r = hold_check(bodies, h, pairs=[(0, 1)])
    assert r.pairs[(0, 1)]["level"] == "locked" and r.own_directions == {}
    r2 = hold_check(bodies, h, pairs=[(0, 1)], own_directions=True)
    assert r2.pairs[(0, 1)]["level"] == "hooked" and (0, 1) in r2.own_directions


def test_own_direction_names():
    """A pair's own direction has a plain name that reads back to its vector, an opposite, a level and words."""
    from ajslice.optimize.hold import _opposite, classify, direction_name, direction_vector, free_words
    u = np.asarray(QA_AXIS)
    nm = direction_name(u)
    assert nm == "up 72.0° toward 20.0°"
    assert _angle(direction_vector(nm), u) < 0.1
    assert _opposite(nm) == "down 72.0° toward 200.0°"
    assert direction_name((0.0, 0.0, 1.0)) == "up" and direction_name((1.0, 0.0, 0.0)) == "in-plane 0°"
    assert direction_name((math.cos(0.3), math.sin(0.3), 0.0)) == "in-plane 17.2°"
    assert classify([nm]) == {"level": "hooked", "free": [nm], "lifts": "up"}
    assert classify([nm, _opposite(nm)])["level"] == "loose"
    assert free_words([nm]) == "comes off at an angle upward"
    assert "slides out sideways" in free_words(["in-plane 17.2°"])


# --------------------------------------------------------------------------- #
# the sweep: the same peg and bore at every tilt — free; with a head wider than the bore — locked
# --------------------------------------------------------------------------- #
_TILTS = (0.0, 15.0, 30.0, 45.0, 60.0, 72.0, 85.0)
_AZ = (0.0, 20.0, 45.0)


def _check_sweep_point(tilt: float, az: float) -> None:
    rec, axis, res = _peg_reading(tilt, az, head=False)
    assert rec["level"] != "locked", (tilt, az, rec)
    from ajslice.optimize.hold import direction_vector
    # every way off the peg's part has is the bore's axis, outward (within the 20 µm play over the 180 µm in the bore)
    assert all(_angle(direction_vector(n), axis) < 7.0 for n in rec["free"]), (tilt, az, rec["free"])
    rec2, _axis, res2 = _peg_reading(tilt, az, head=True)
    assert rec2["level"] == "locked" and rec2["free"] == [], (tilt, az, rec2)


@pytest.mark.parametrize("tilt,az", [(72.0, 20.0), (30.0, 45.0)])
def test_peg_and_bore_sweep_fast_points(tilt, az):
    """Two points of the sweep in the fast tier (the whole sweep is nightly)."""
    _check_sweep_point(tilt, az)


@pytest.mark.nightly
@pytest.mark.parametrize("tilt", _TILTS)
def test_peg_and_bore_sweep(tilt):
    """At tilts 0–85° from the vertical and azimuths 0°, 20°, 45°: the peg in the bore reads free at every tilt (its
    way off is the bore's axis), the peg with a head wider than the bore reads locked at every tilt."""
    for az in _AZ:
        _check_sweep_point(tilt, az)


# --------------------------------------------------------------------------- #
# a locked pair stays locked: the link family's locked links at preset 300
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["SYNTH_v170_kr_base", "SYNTH_v170_ball_socket", "SYNTH_v170_corner",
                                  "SYNTH_v170_tilt45"])
def test_the_family_s_locked_links_stay_locked(name):
    """The pair's own directions are tried on each locked link (the 66 leave it locked) and none frees it."""
    import json
    import trimesh
    from ajslice.optimize.hold import hold_check
    man = json.loads((FIX / "MANIFEST.json").read_text(encoding="utf-8"))
    e = man["files"][f"{name}.stl"]
    prof = _profile("300")
    bodies = _bodies(trimesh.load(FIX / f"{name}.stl", force="mesh"), prof, float(e["native_height_um"]))
    res = hold_check(bodies, float(prof.layer_height_mm))
    locked = [k for k, r in res.pairs.items() if r["level"] == "locked"]
    assert locked and all(k in res.own_directions and res.own_directions[k] >= 1 for k in locked)
    assert len(locked) == sum(1 for ln in e["links"] if ln["hold"] == "locked")


def test_a_near_miss_is_refined(monkeypatch):
    """When no candidate frees the part but the nearest meets the other on few lines (here: QA's bore axis turned 9°,
    the only candidate), the rings around it find the way off; a candidate far from any way off is not refined."""
    import trimesh
    from ajslice.optimize import hold as H
    prof = _profile("300")
    bodies = _bodies(trimesh.load(FIX / "SYNTH_v170_tilted_bore.stl", force="mesh"), prof, 439.13)
    h = float(prof.layer_height_mm)
    vols = [sum(float(s.area) for s in b if s is not None) for b in bodies]
    sense = -1.0 if vols[0] > vols[1] else 1.0         # body 0 (the block) leaves along −axis
    d = sense * np.asarray(QA_AXIS)
    e = np.cross(d, [0.0, 0.0, 1.0])
    e /= np.linalg.norm(e)
    near = math.cos(math.radians(9)) * d + math.sin(math.radians(9)) * np.cross(e, d)
    monkeypatch.setattr(H, "own_candidates", lambda Pa, Pb, p, h_: [near])
    r = H.hold_check(bodies, h)
    assert r.pairs[(0, 1)]["level"] == "hooked" and r.own_directions[(0, 1)] == 1 + 2 * H.HOLD_REFINE_RING
    assert all(_angle(H.direction_vector(n), d) < 7.0 for n in r.pairs[(0, 1)]["free"])
    far = math.cos(math.radians(40)) * d + math.sin(math.radians(40)) * np.cross(e, d)
    monkeypatch.setattr(H, "own_candidates", lambda Pa, Pb, p, h_: [far])
    r = H.hold_check(bodies, h)
    assert r.pairs[(0, 1)]["level"] == "locked" and r.own_directions[(0, 1)] == 1
