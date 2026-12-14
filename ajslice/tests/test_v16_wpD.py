"""
v1.6 — a written design always reopens (D4, D7).

D4: a design that cannot be opened or evaluated is no answer — the point of the software is to show the print users
how their prgs will build.  Read as written in docs/PLAN_v1.6.md (D4, [VERIFY]):

* the test of a design is its own plan — written (the "design" block of <name>_plan.json: its layer sections and drop
  columns, the meta its slice reads, the profile), read back, sliced and checked again: the same build (layers,
  columns, paths, features, FAIL / WARN layers, every flag count) and 0 FAIL, else it is neither offered nor written;
* `save_candidate` writes the .lsp, the plan and the summary first and the STL last: a refused STL leaves the three
  files, "stl_refused" in the summary, and the CLI says so in one line;
* the offer and the export check cannot disagree: the STL's check runs once per design (`verified_candidate_mesh`),
  shared by the CLI and the app;
* D7: `ajslice optimize` exits 0 when the design already prints.

SYNTHETIC designs only: small stacks built here, at presets 300, 300-LFP and 300-NMC.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

from shapely.geometry import Point, Polygon, box  # noqa: E402

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize import candidates as C  # noqa: E402
from ajslice.optimize import stack as S  # noqa: E402
from ajslice.optimize.contracts import Candidate, Metrics, OpReport, PillarSpec, SectionStack  # noqa: E402
from ajslice.pipeline import slice_sections  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SYN = REPO / "fixtures" / "synthetic_v160"
PRESETS = {"300": lambda: ProcessProfile.from_nozzle(300, critical_angle_deg=40.0, layer_height_um=2.0,
                                                     arc_diameter_um=30.0),
           "300-LFP": lambda: ProcessProfile.from_nozzle("300-LFP"),
           "300-NMC": lambda: ProcessProfile.from_nozzle("300-NMC")}


def post_and_pad(prof, *, n: int = 30, pillar: bool = True) -> SectionStack:
    """A 3-layer pad with a wall and a post standing on it (the post a drop column the slicer is told about, or the
    post as sections) — ours, 30 layers; it prints at every preset."""
    dz = float(prof.layer_height_mm)
    secs = []
    for k in range(n):
        if k < 3:
            g = box(-0.12, -0.08, 0.12, 0.08)
        else:
            g = box(0.03, -0.08, 0.11, 0.08)                         # a wall 80 µm thick
            if not pillar:
                g = g.union(Point(-0.06, 0.0).buffer(0.0175, quad_segs=6))
        secs.append(g)
    pills = [PillarSpec(id="post", k0=3, centers=[(-0.06, 0.0)] * (n - 3), radius_mm=0.0175)] if pillar else []
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz,
                        name="SYNTH_wpD_post", pillars=pills, meta={"source": "SYNTH_wpD", "scale_note": "x1"})


def candidate_of(st: SectionStack, prof, name: str = "SYNTH design") -> Candidate:
    res = slice_sections(st, prof, name=st.name)
    C.settle_flags(st, res, prof)
    c = H.status_counts(H.layer_status_for(res)["statuses"])
    m = Metrics(volume_iou=1.0, silhouette_iou={"top": 1.0, "front": 1.0, "side": 1.0}, mean_dist_um=0.0,
                max_dist_um=0.0, volume_ratio=1.0, added_mm3=0.0, removed_mm3=0.0, fail_layers=c["fail"],
                warn_layers=c["warn"])
    return Candidate(name=name, intent="preserve", ops=[OpReport(op="widen_below", summary="a test design")],
                     stack=st, metrics=m, result=res, mesh=S.stack_to_mesh(st, per_body=True, profile=prof))


# --------------------------------------------------------------------------- #
# the plan holds the design: written, read back, the same bit for bit
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", list(PRESETS))
def test_the_plan_reads_back_the_design_and_its_profile_exactly(preset):
    prof = PRESETS[preset]()
    st = post_and_pad(prof)
    st.meta["keep_open"] = {5: Point(0.0, 0.0).buffer(0.01)}           # a kept-open space on one layer
    st.meta["traced"] = [{"k0": 3, "k1": 6, "xy": (0.0, 0.0), "r": 0.01}]
    doc = json.loads(json.dumps(C.design_plan_doc(st, prof), default=str))
    st2, prof2 = C.design_plan_stack(doc)
    assert prof2 == prof                                               # every field, a width table's keys too
    assert st2.n_layers == st.n_layers and st2.z_mm == st.z_mm and st2.layer_height_mm == st.layer_height_mm
    assert all(a.wkb == b.wkb for a, b in zip(st.sections, st2.sections))
    assert [(p.id, p.k0, p.radius_mm, p.centers) for p in st2.pillars] == \
        [(p.id, p.k0, p.radius_mm, p.centers) for p in st.pillars]
    assert st2.meta["keep_open"][5].wkb == st.meta["keep_open"][5].wkb and st2.meta["keep_open"][4] is None
    assert st2.meta["traced"] == [{"k0": 3, "k1": 6, "xy": [0.0, 0.0], "r": 0.01}]
    assert len(doc["sections"]["wkb"]) == 2                            # each distinct section once (pad, wall)


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("pillar", [True, False])
def test_a_design_reopens_from_its_plan_to_the_same_build(preset, pillar):
    """THE TEST OF A DESIGN (D4): its plan written, read back, sliced again — the same counts, 0 FAIL."""
    prof = PRESETS[preset]()
    st = post_and_pad(prof, pillar=pillar)
    c = candidate_of(st, prof)
    assert c.metrics.fail_layers == 0, H.status_counts(H.layer_status_for(c.result)["statuses"])
    why, rec = C.plan_reopen_check(st, c.result, prof)
    assert why is None, why
    assert rec["build"] == C.plan_counts(c.result) and rec["build"]["fail_layers"] == 0
    assert rec["build"]["columns"] == (1 if pillar else rec["build"]["columns"]) and len(rec["sha256"]) == 64


def test_a_plan_that_reopens_to_another_build_or_with_a_fail_is_refused():
    prof = PRESETS["300"]()
    st = post_and_pad(prof)
    c = candidate_of(st, prof)
    other = post_and_pad(prof, n=32)                                   # the result is not this design's
    why, _ = C.plan_reopen_check(other, c.result, prof)
    assert why and why.startswith("its plan, opened again, shows a different build") and "layers 30 → 32" in why
    flat = SectionStack(sections=[box(-0.1, -0.1, 0.1, 0.1)] * 4 + [box(-0.3, -0.1, 0.3, 0.1)] * 4,
                        z_mm=[(k + 0.5) * 0.002 for k in range(8)], layer_height_mm=0.002, name="SYNTH_ledge")
    res = slice_sections(flat, prof, name="SYNTH_ledge")                # a 200 µm flat ledge: FAIL
    why, _ = C.plan_reopen_check(flat, res, prof)
    assert why and "fails on" in why and "FAIL" in why


# --------------------------------------------------------------------------- #
# F3 traced: a hole on the edge of the STL's noise rule refused every mesh
# --------------------------------------------------------------------------- #
#: layer 19's hole in the SYNTH_v160_bracket's "Hollow support" design at 300 µm, preset 300, as 1.5.0 made it (ours):
#: 144.5 µm², 5.45 µm across (inscribed circle) — just under a tenth of a line.  The noise rule kept it in the design and
#: filled it in the mesh simplified by 10 nm, so every mesh was refused ("re-cut off on 1 layer [19]")
HOLE19 = [
    (-0.1628492628, -0.0192370298),
    (-0.1627743012, -0.0188601791),
    (-0.1627741572, -0.0188592083),
    (-0.1627410885, -0.0185234617),
    (-0.1627410404, -0.0185225188),
    (-0.1627316021, -0.0159946658),
    (-0.1627316174, -0.0159946287),
    (-0.1589960911, -0.0159947311),
    (-0.1589890193, -0.0159918017),
    (-0.1589860908, -0.0159847295),
    (-0.1589897865, 0.0068301633),
    (-0.1561298421, 0.0062233437),
    (-0.1561279673, 0.0062231279),
    (-0.1543380082, 0.0061871773),
    (-0.1543349315, -0.0128067998),
    (-0.1543348859, -0.0128077515),
    (-0.1543251847, -0.0129090516),
    (-0.1543311026, -0.0129103474),
    (-0.1543349134, -0.0129182036),
    (-0.1543334787, -0.0217752287),
    (-0.1543451795, -0.0217729125),
    (-0.1543511985, -0.0217735911),
    (-0.1543557216, -0.0217776197),
    (-0.1545164675, -0.0220485623),
    (-0.1547081775, -0.0216898909),
    (-0.1547092665, -0.0216882609),
    (-0.1549997486, -0.0213342989),
    (-0.1550011347, -0.0213329127),
    (-0.1553550887, -0.021042421),
    (-0.1553567186, -0.0210413319),
    (-0.1557605429, -0.0208254735),
    (-0.155762354, -0.0208247233),
    (-0.1562005304, -0.0206917933),
    (-0.156202453, -0.0206914108),
    (-0.1566581431, -0.0206465174),
    (-0.1566591233, -0.0206464693),
    (-0.1627319115, -0.0206463028),
    (-0.1627316343, -0.0206455),
    (-0.1627741384, -0.0201175538),
    (-0.1627742983, -0.0201164054),
    (-0.1628492547, -0.0197395673),
    (-0.1628494931, -0.0197386154),
    (-0.16292543, -0.0194882804),
    (-0.1628495013, -0.0192379817),
    (-0.1628492628, -0.0192370298)
]

#: layer 53's hole in the SYNTH_v160_mug's "Hollow support" design at 400 µm, preset 300, on 1.6 (ours): a 42 µm² sliver
#: 3.3 µm across — the noise rule's erosion (2 segments a quarter circle) leaves a 0.003 µm² residue in it and calls it
#: wider than a tenth of a line, so the design kept it, its mesh filled it ("re-cut off on 1 layer [53]", no STL)
HOLE53 = [
    (0.2271627412, 0.0396901908),
    (0.227162734, 0.0396902158),
    (0.2271600186, 0.0396997196),
    (0.2271600115, 0.0396997446),
    (0.2269555953, 0.0404082178),
    (0.2279311309, 0.0409296524),
    (0.2279342509, 0.0409266693),
    (0.2279419026, 0.0409268409),
    (0.2279471919, 0.0409323728),
    (0.2282906106, 0.0418170448),
    (0.2285036938, 0.0416182649),
    (0.228505344, 0.041617018),
    (0.2288523306, 0.0414073802),
    (0.2288542021, 0.0414064995),
    (0.2292368946, 0.0412727304),
    (0.2292389072, 0.0412722535),
    (0.2292912288, 0.0412654628),
    (0.2264393834, 0.0282476707),
    (0.2255435182, 0.0252943992),
    (0.224625246, 0.0235764326),
    (0.2243157655, 0.0237832208),
    (0.2240454688, 0.0240535176),
    (0.223833098, 0.024371353),
    (0.2236868144, 0.0247245128),
    (0.2236122397, 0.0250994251),
    (0.2236122397, 0.0254816825),
    (0.2236254156, 0.0255479221),
    (0.2236228147, 0.0255568055),
    (0.223505107, 0.0256791741),
    (0.2232677954, 0.0259800582),
    (0.2230611152, 0.0263027521),
    (0.2228870565, 0.0266441488),
    (0.2227472953, 0.0270009609),
    (0.2226612132, 0.0273058685),
    (0.2226578118, 0.0273109798),
    (0.2226520648, 0.0273131402),
    (0.2226496921, 0.0273132531),
    (0.2272769995, 0.0392335408),
    (0.2272773922, 0.0392395299),
    (0.2272212297, 0.0394697174),
    (0.2272212235, 0.0394697426),
    (0.2272188557, 0.039479339),
    (0.2272188495, 0.0394793642),
    (0.227214064, 0.0394985444),
    (0.2272140577, 0.0394985696),
    (0.22721164, 0.0395081535),
    (0.2272116336, 0.0395081787),
    (0.2272018635, 0.0395464883),
    (0.227201857, 0.0395465135),
    (0.2271993895, 0.0395560847),
    (0.227199383, 0.0395561098),
    (0.2271943984, 0.0395752393),
    (0.2271943918, 0.0395752644),
    (0.2271918746, 0.0395848226),
    (0.2271918679, 0.0395848478),
    (0.227191761, 0.0395852497),
    (0.2271917542, 0.0395852748),
    (0.2271891874, 0.0395948198),
    (0.2271891806, 0.0395948449),
    (0.2271839973, 0.0396139214),
    (0.2271839905, 0.0396139465),
    (0.227181374, 0.039623478),
    (0.2271813671, 0.0396235031),
    (0.2271708025, 0.0396616013),
    (0.2271707955, 0.0396616263),
    (0.2271681296, 0.0396711441),
    (0.2271681225, 0.0396711692),
    (0.2271627412, 0.0396901908)
]


def holed_stack(prof, ring=None) -> SectionStack:
    hole = Polygon(ring or HOLE19)
    cx, cy = hole.centroid.x, hole.centroid.y
    full = box(cx - 0.05, cy - 0.05, cx + 0.05, cy + 0.05)
    holed = Polygon(full.exterior, [list(hole.exterior.coords)])
    h = float(prof.layer_height_mm)
    return SectionStack(sections=[full] * 3 + [holed] + [full] * 3, z_mm=[(k + 0.5) * h for k in range(7)],
                        layer_height_mm=h, name="SYNTH_wpD_hole")


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("which", ["bracket 19", "mug 53"])
def test_a_hole_on_the_edge_of_the_noise_rule_no_longer_refuses_the_stl(preset, which, monkeypatch):
    import shapely
    prof = PRESETS[preset]()
    ring = HOLE19 if which == "bracket 19" else HOLE53
    width = S._width_mm(Polygon(ring)) * 1000.0
    assert (5.44 < width < 5.46) if which == "bracket 19" else (3.30 < width < 3.32), width   # ours, µm
    st = holed_stack(prof, ring)
    lim = S.noise_limits(st, prof)
    raw = S.clean_section(st.sections[3], lim)
    simp = S.clean_section(S._simplify_parts(shapely.normalize(st.sections[3]), S.MESH_TOL_MM, None), lim)
    holes = [sum(len(p.interiors) for p in S._polygons_of(g)) for g in (raw, simp)]
    assert holes == [1, 0], holes                                      # the cause: the rule's two copies disagree
    m = S.verified_mesh(st, prof)                                      # now: the STL is written
    assert m.metadata["mesh_report"]["verified"].startswith("reopened")
    monkeypatch.setattr(S, "_noise_hole", lambda *a, **kw: False)     # without the excuse: refused, as before
    with pytest.raises(S.ExportRefused) as ei:
        S.verified_mesh(st, prof)
    assert "layer 3 would differ from the design" in ei.value.reason


def test_a_real_missing_hole_is_still_a_difference():
    """The band excuses only a hole on the edge of the noise rule: a 20 µm hole the re-cut fills is still off."""
    prof = PRESETS["300"]()
    st = holed_stack(prof)
    filled = SectionStack(sections=[st.sections[0]] * 7, z_mm=list(st.z_mm), layer_height_mm=st.layer_height_mm)
    assert S.recut_off_layers(st, filled, prof) == []                   # the 5.45 µm hole: either way
    assert S.recut_off_layers(filled, st, prof) == []
    sq = [(c[0] - 0.01, c[1] - 0.01) for c in [Polygon(HOLE19).centroid.coords[0]]][0]
    big = holed_stack(prof, [sq, (sq[0] + 0.02, sq[1]), (sq[0] + 0.02, sq[1] + 0.02), (sq[0], sq[1] + 0.02)])
    assert S.recut_off_layers(big, filled, prof) == [3]
    assert S.recut_off_layers(filled, big, prof) == [3]


# --------------------------------------------------------------------------- #
# F3 traced: a leaning strut's prism put every re-cut drop half a step off its centre
# --------------------------------------------------------------------------- #
def strut_stack(prof, f1: float = 0.70, f2: float = 0.82) -> SectionStack:
    """A 3-layer pad and a strut leaning at f1, then f2, of the step the critical angle allows (two runs of 20 drops)
    — the table's re-angled drop columns in small (ours)."""
    import math
    h = float(prof.layer_height_mm)
    allow = h / math.tan(math.radians(float(prof.critical_angle_deg)))
    cents, x = [], 0.0
    for i in range(40):
        cents.append((x, 0.0))
        x += (f1 if i < 19 else f2) * allow
    secs = [box(-0.06, -0.06, 0.06, 0.06)] * 3 + [Polygon()] * 40
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(43)], layer_height_mm=h, name="SYNTH_wpD_strut",
                        pillars=[PillarSpec(id="s", k0=3, centers=cents, radius_mm=0.0175)])


def fail_set(st, prof) -> set:
    return S.fail_layers_of_statuses(H.layer_status_for(slice_sections(st, prof))["statuses"])


@pytest.mark.parametrize("preset", list(PRESETS))
def test_a_leaning_strut_reopens_from_its_stl_at_its_drop_centres(preset):
    """F3 (the SYNTH table: "9 new FAIL layers" on reopen, every mesh refused).  The prism of a run of leaning drops ran
    from the first drop's centre on its slab's bottom face to the last one's on the top face: each re-cut drop sat up to
    half a step off, and where two runs meet the step grew by half of each — ANGLE FAIL on reopen at layer 23 here
    (preset 300: re-cut −0.91 / +1.04 µm off the drops, ours).  Now every re-cut drop is the design's own."""
    prof = PRESETS[preset]()
    st = strut_stack(prof)
    assert fail_set(st, prof) == fail_set(S.plain_stack(st, prof), prof) == set()
    m = S.stack_to_mesh(st, per_body=True, profile=prof, tol_mm=S.MESH_TOL_MM)
    rc = S.reopen_stack(m, prof)
    off = [abs(rc.sections[3 + i].centroid.x - c[0]) for i, c in enumerate(st.pillars[0].centers)]
    assert max(off) < 1e-5, max(off) * 1000                            # within 10 nm of every drop's centre
    assert S.reopen_fail_layers(m, prof) == set()
    S.clear_reopen_cache()
    assert S.verified_mesh(st, prof).metadata["mesh_report"]["verified"].startswith("reopened")


@pytest.mark.parametrize("preset", list(PRESETS))
def test_the_v11_pinch_fixture_no_longer_pinches(preset):
    """v1.1 P2's strut held by its own layers pinched the mesh where the old prism's cross-section met the layer's own
    drop disc; through the drops' slice planes it is closed without the pinch repair (`test_v11_p2` keeps the old
    axis to test the repair)."""
    from .test_v11_p2 import edge_use, synth_strut_in_block
    prof = PRESETS[preset]()
    keep = S.PINCH_GROW_MM
    S.PINCH_GROW_MM = ()
    try:
        m = S.stack_to_mesh(synth_strut_in_block(True), per_body=True, profile=prof)
    finally:
        S.PINCH_GROW_MM = keep
    assert set(edge_use(m)) == {2} and "pinch_edges" not in m.metadata["mesh_report"]


# --------------------------------------------------------------------------- #
# F3 traced: one pinch edge made every layer of its body "bad"
# --------------------------------------------------------------------------- #
def test_an_open_shell_is_repaired_where_it_is_open_not_on_every_layer():
    """The SYNTH table at 300 µm (preset 300, ours): its 10 nm mesh had ONE edge used by 4 faces, where the outlines
    of layers 92–94 meet in a point; `check_written_mesh` marked all 104 layers of that body bad, the stronger hairline
    radius rebuilt them all, and the STL reopened with 9 FAIL layers.  Now only the layers at the open or pinched
    edges are rebuilt (91–94 there).  Here: two blocks meeting along one edge at the face between layers 9 and 10."""
    import trimesh
    prof = PRESETS["300"]()
    h = float(prof.layer_height_mm)
    a = trimesh.creation.box(bounds=[(0.0, 0.0, 0.0), (0.1, 0.1, 10 * h)])
    b = trimesh.creation.box(bounds=[(0.1, 0.0, 10 * h), (0.2, 0.1, 20 * h)])
    m = trimesh.util.concatenate([a, b])
    m.merge_vertices()
    st = SectionStack(sections=[box(0.0, 0.0, 0.1, 0.1)] * 10 + [box(0.1, 0.0, 0.2, 0.1)] * 10,
                      z_mm=[(k + 0.5) * h for k in range(20)], layer_height_mm=h, name="SYNTH_wpD_pinch")
    chk = S.check_written_mesh(m, st, prof)
    assert chk["shells"] and chk["shells"]["open"] >= 1 and not chk["ok"]
    assert chk["bad_layers"] == [9, 10], chk["bad_layers"]


def test_an_exact_mesh_not_closed_is_patched_at_its_pinch_before_any_hairline(monkeypatch):
    """The SYNTH table (ours): the stronger hairline radius closed its one pinch by opening away a sub-µm sliver of
    layer 92 that the slicer prints, and layer 93 then FAILed SUPPORT on reopen (a 22.6 µm jut) — no STL.  Now an exact
    mesh that is not closed first gets a 50 nm disc at each open or pinched point, on the layer below it (the table:
    closed in one round, no FAIL).  The pinch itself only appears in the whole table's mesh; here the check reports one
    at a block's corner once."""
    import math
    prof = PRESETS["300"]()
    h = float(prof.layer_height_mm)
    st = SectionStack(sections=[box(0.0, 0.0, 0.1, 0.1)] * 10, z_mm=[(k + 0.5) * h for k in range(10)],
                      layer_height_mm=h, name="SYNTH_wpD_block")
    b = S.layer_bounds_mm(st)
    pt = (0.1, 0.1, float(b[5]))                                       # a corner on the face between layers 4 and 5
    assert S._pinch_layer(st, pt) == 4                                 # the layer below
    assert S._pinch_layer(st, (0.3, 0.3, float(b[5]))) is None         # never an island
    real, seen = S.check_written_mesh, []

    def once_open(mesh, stack, profile, **kw):
        out = real(mesh, stack, profile, **kw)
        seen.append(int(mesh.metadata["mesh_report"].get("patched_points", 0)))
        if len(seen) == 1:
            out.update(shells={"open": 1, "inside_out": 0}, open_points=[pt], bad_layers=[4, 5], ok=False)
        return out
    monkeypatch.setattr(S, "check_written_mesh", once_open)
    m = S.verified_mesh(st, prof)
    rep = m.metadata["mesh_report"]
    assert seen == [0, 1] and rep["patched_points"] == 1
    assert "1 pinch point(s) patched" in rep["verified"] and "rebuilt" not in rep["verified"]
    ps = S._patched_stack(st, {4: [pt[:2]]})
    added = ps.sections[4].area - st.sections[4].area
    assert 0 < added <= math.pi * S.PINCH_PATCH_MM ** 2                # more material, ≤ 0.008 µm²
    assert all(abs(g.area - ps.sections[4].area) < 1e-15 for g in ps.sections)   # (one run: its first section)
    assert all(g.wkb == st.sections[0].wkb for g in st.sections)       # the design itself is never changed


# --------------------------------------------------------------------------- #
# save_candidate: the .lsp, plan and summary first, the STL last
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", list(PRESETS))
def test_a_refused_stl_leaves_the_lsp_plan_and_summary_and_says_why(preset, monkeypatch, tmp_path):
    prof = PRESETS[preset]()
    c = candidate_of(post_and_pad(prof), prof)
    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the fake takes it and, as before, makes every mesh reopen with a FAIL
    monkeypatch.setattr(S, "reopen_fail_layers", lambda mesh, profile, known=None: {7})
    paths = C.save_candidate(c, tmp_path / "d")
    assert "stl" not in paths and set(paths) == {"plan_json", "lsp", "summary_json"}
    names = sorted(p.name for p in (tmp_path / "d").iterdir())
    assert names == sorted(p.name for p in paths.values()), names     # no STL on disk
    sj = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    pj = json.loads(paths["plan_json"].read_text(encoding="utf-8"))
    assert sj["stl_refused"].startswith("the design STL is not written") and "FAIL" in sj["stl_refused"]
    assert pj["stl_refused"] == sj["stl_refused"] == c.stack.meta["stl_refused"]
    assert not any(f.endswith(".stl") for f in sj["files"] + pj["files"])
    res2, got = C.reopen_design_plan(paths["plan_json"])               # the written plan reopens: the same build
    assert got == pj["design"]["build"] == C.plan_counts(c.result) and got["fail_layers"] == 0
    assert got["features"] == pj["predicted_features"] and got["columns"] == pj["n_columns"]
    assert c.result.plan.name in paths["lsp"].read_text(encoding="utf-8")


def test_a_written_stl_comes_last_and_the_check_runs_once(monkeypatch, tmp_path):
    prof = PRESETS["300"]()
    c = candidate_of(post_and_pad(prof), prof)
    order, real_write, calls = [], Path.write_bytes, []
    real_verify = S.verified_mesh

    def spy_verify(*a, **kw):
        calls.append(1)
        return real_verify(*a, **kw)

    def spy_write(self, data):
        order.append(self.suffix)
        return real_write(self, data)
    monkeypatch.setattr(S, "verified_mesh", spy_verify)
    monkeypatch.setattr(Path, "write_bytes", spy_write)
    paths = C.save_candidate(c, tmp_path / "d")
    assert paths["stl"].exists() and order[-1] == ".stl"
    assert all(paths[k].stat().st_mtime_ns <= paths["stl"].stat().st_mtime_ns for k in ("lsp", "plan_json",
                                                                                       "summary_json"))
    sj = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert "stl_refused" not in sj and any(f.endswith(".stl") for f in sj["files"])
    from ajslice.gui import design as D
    m, how = D.design_mesh(c)                                          # the app's Export: the same verdict, reused
    assert how == "per_body" and len(calls) == 1


def test_a_plan_that_does_not_reopen_is_not_written(monkeypatch, tmp_path):
    prof = PRESETS["300"]()
    c = candidate_of(post_and_pad(prof), prof)
    real = C.reopen_design_plan

    def off_by_one(doc, **kw):                                         # the reopen shows one path more
        res, got = real(doc, **kw)
        return res, dict(got, paths=got["paths"] + 1)
    monkeypatch.setattr(C, "reopen_design_plan", off_by_one)
    with pytest.raises(C.PlanReopenRefused) as ei:
        C.save_candidate(c, tmp_path / "d")
    assert "shows a different build" in ei.value.reason and "paths" in ei.value.reason
    assert not (tmp_path / "d").exists()


# --------------------------------------------------------------------------- #
# the offer and the export check cannot disagree: one check, its verdict kept with the design
# --------------------------------------------------------------------------- #
def test_the_offer_the_cli_save_and_the_app_export_share_one_stl_verdict(monkeypatch, tmp_path):
    """F3: the offer gate passed, the STL check refused, nothing was written.  Now the design is offered on its plan
    (D4: it reopened, 0 FAIL) and the export's own check runs once — at the CLI's save or at the app's Export, never
    during the optimizer run — and its verdict stays with the design, so the other reads it: on the same object, and
    after a pickle (the app's worker process and project file carry the design that way)."""
    import pickle

    import trimesh
    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the fake takes it and, as before, makes every mesh reopen with a FAIL
    monkeypatch.setattr(S, "reopen_fail_layers", lambda mesh, profile, known=None: {3})
    calls = []
    real = S.verified_mesh

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)
    monkeypatch.setattr(S, "verified_mesh", counted)
    prof = PRESETS["300-LFP"]()
    mush = REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"
    cands = C.optimize(trimesh.load(str(mush)), prof, intent="solid", operators=("widen_below",), max_candidates=1)
    assert len(cands) == 1, (cands.why, cands.notes)                   # offered although its STL will be refused
    c = cands[0]
    assert c.stack.meta["plan_reopen"]["build"]["fail_layers"] == 0 and calls == []
    paths = C.save_candidate(c, tmp_path / "c")                        # the CLI: the check runs here, once
    chk = c.stack.meta["stl_check"]
    assert chk["ok"] is False and chk["reason"].startswith("the design STL is not written") and "FAIL" in chk["reason"]
    assert "stl" not in paths and json.loads(paths["summary_json"].read_text(encoding="utf-8"))["stl_refused"] == \
        chk["reason"]
    from ajslice.gui.export import design_stl
    for d in (c, pickle.loads(pickle.dumps(c))):                       # the app: the same verdict, no second run
        data, note = design_stl(d)
        assert data is None and note == chk["reason"]
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# the CLI: one line for a refused STL; D7
# --------------------------------------------------------------------------- #
def test_cli_writes_a_design_without_its_stl_and_says_so_in_one_line(monkeypatch, tmp_path, capsys):
    from ajslice.cli import main
    prof = PRESETS["300"]()
    cands = C.Candidates([candidate_of(post_and_pad(prof), prof, "Hollow support")],
                         original={"fail_layers": 3, "warn_layers": 0})
    monkeypatch.setattr(C, "optimize", lambda mesh, p, **kw: cands)
    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the fake takes it and, as before, makes every mesh reopen with a FAIL
    monkeypatch.setattr(S, "reopen_fail_layers", lambda mesh, profile, known=None: {7})
    out = tmp_path / "opt"
    rc = main(["optimize", str(SYN / "SYNTH_v160_sphere.stl"), "--intent", "preserve", "--preset", "300",
               "--crit", "40", "--layer", "2", "--droplet", "30", "--height", "300", "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    lines = [ln for ln in cap.err.splitlines() if "without its STL" in ln]
    assert len(lines) == 1 and lines[0].startswith("note: candidate #1 (Hollow support): written without its STL")
    assert "FAIL" in lines[0]                                          # the reason, in the same line
    folder = next(p for p in out.iterdir() if p.is_dir())
    assert {p.suffix for p in folder.iterdir()} == {".lsp", ".json"}
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["candidates"][0]["stl_refused"] and "stl" not in summ["candidates"][0]["files"]
    assert "without an STL: #1" in cap.out


def test_cli_exits_0_when_the_design_already_prints(tmp_path, capsys):
    """D7 (F10): the review's gear at 200 µm printed "already prints at this size" and exited 1."""
    from ajslice.cli import main
    p = tmp_path / "SYNTH_wpD_block.stl"
    import trimesh
    trimesh.creation.box(extents=(0.3, 0.2, 0.06)).export(p)
    out = tmp_path / "opt"
    rc = main(["optimize", str(p), "--intent", "preserve", "--preset", "300", "--crit", "40", "--layer", "2",
               "--droplet", "30", "--height", "60", "--out", str(out)])
    cap = capsys.readouterr()
    assert "already prints at this size" in cap.err and rc == 0, cap.err


# --------------------------------------------------------------------------- #
# the app: such a design opens as the current result; Export greys only the STL row and says why
# --------------------------------------------------------------------------- #
pytest.importorskip("PySide6")
from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401


def test_the_app_opens_a_written_design_without_its_stl_and_greys_only_that_row(win, monkeypatch, tmp_path):
    """Item 4 / D4: the CLI's folder without an STL opens again from its plan (`design.candidate_from_plan`) as the
    current result, showing the same build; Export greys only the STL row and says why."""
    from ajslice.gui import design as D
    prof = H.build_profile(300, {})
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    c = candidate_of(post_and_pad(prof), prof, "Hollow support")
    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the fake takes it and, as before, makes every mesh reopen with a FAIL
    monkeypatch.setattr(S, "reopen_fail_layers", lambda mesh, profile, known=None: {7})
    paths = C.save_candidate(c, tmp_path / "d")
    assert "stl" not in paths
    c2 = D.candidate_from_plan(paths["plan_json"])                    # opened again from its plan
    assert C.plan_counts(c2.result) == C.plan_counts(c.result) and c2.result.plan.name == c.result.plan.name
    win.install_candidate(c2)
    settle(win)
    ps = win._plans.get("stl")
    assert ps is not None and ps.result is c2.result and ps.optimized["candidate"] is c2     # the current result
    win.open_export()
    xs = win._export_sheet
    assert wait(lambda: xs.bundle is not None and xs.stl_done, 300)
    assert xs.stl is None and not xs.r_stl.btn.isEnabled()
    assert "not written" in xs.r_stl.what.text() and "FAIL" in xs.r_stl.btn.toolTip()
    assert xs.r_lsp.btn.isEnabled() and xs.r_plan.btn.isEnabled() and xs.r_sum.btn.isEnabled()
    win.dialogs.ask = lambda *a: "discard"
