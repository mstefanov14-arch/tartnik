"""
v1.1 fix round 2,: an exported design reopens exactly
as designed.

* The fault found on Benchy (layer 204 re-cut 45 % short, a FAIL on reopen): two walls of one section that pass a
  few nanometres apart (offset arcs meeting) are joined by the slicer's 10 nm merge of cut points, its loops cross,
  the layer comes back wrong.  Rebuilt here as two lobes whose outlines kiss 3.5 nm apart: the old mesh reproduces
  it, the new one (`stack.regularize_section`: necks and gaps under 50 nm opened / closed) reopens like the design.
* Every mesh Export writes is re-checked, the 10 nm one too (`stack.verified_mesh` → `check_written_mesh`); a mesh
  that would still reopen with a FAIL the design does not have is never written (`ExportRefused`, a plain reason).
* Clean shells: every STL holds its bodies only — closed, outward, no noise shell; a closed void belongs to the body
  around it (`stack.mesh_shells`, the one count `gui.design.bodies_of` / the Export note show).
* The low-poly Solid body keeps the design's material (an island, the top) — `lowpoly.cover_design`.

SYNTHETIC inputs only: stacks built here.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import shapely  # noqa: E402
import trimesh  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import MultiPolygon, Point, box  # noqa: E402

from ajslice.optimize import stack as S  # noqa: E402
from ajslice.optimize.contracts import Candidate, OpReport, PillarSpec, SectionStack  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

PROFILES = {"300@40": lambda: H.build_profile(300, {}), "300-LFP@55": lambda: H.build_profile("300-LFP", {})}
#: the angles at which the kissing lobes broke the old mesh's re-cut (19–50 % of the layer's area off, ours)
KISS_ANGLES = (10.3, 17.6, 68.7)


def reload(data: bytes):
    return trimesh.load(io.BytesIO(data), file_type="stl")


def stack_of(secs, h, name="SYNTH_f3", pillars=None) -> SectionStack:
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * h for k in range(len(secs))], layer_height_mm=h,
                        name=name, pillars=list(pillars or []))


def fails_of(stack, prof) -> set:
    from ajslice.pipeline import slice_sections
    return S.fail_layers_of_statuses(H.layer_status_for(slice_sections(stack, prof))["statuses"])


def candidate(stack, prof, name="SYNTH_f3 design", ops=None) -> Candidate:
    from ajslice.pipeline import slice_sections
    res = slice_sections(stack, prof, name=stack.name)
    return Candidate(name=name, intent="preserve", ops=list(ops or []), stack=stack, result=res,
                     mesh=S.stack_to_mesh(stack, per_body=True, profile=prof))


# --------------------------------------------------------------------------- #
# the layer-204 fault: two outlines kissing a few nm apart
# --------------------------------------------------------------------------- #
def kiss_section(angle_deg: float, gap: float = 3.5e-6, r: float = 5e-4):
    """Two lobes of one section: A ends in a round of radius `r` (0.5 µm), B hugs it `gap` (3.5 nm) away — the walls
    pass a few nanometres apart over ≈ 1 µm, as the repair's offset arcs met on Benchy's layer 204 — rotated."""
    a = shapely.union(box(-0.12, -0.08, 0.0, 0.08), Point(0.0, 0.0).buffer(r, quad_segs=16))
    b = box(-r * 0.5, -0.08, 0.12, 0.08).difference(a.buffer(gap, quad_segs=64))
    g = S.as_section(MultiPolygon([a] + S._polygons_of(b)))
    return affinity.rotate(g, angle_deg, origin=(0, 0))


def kiss_stack(angle_deg: float, prof) -> SectionStack:
    h = float(prof.layer_height_mm)
    blk = affinity.rotate(box(-0.12, -0.08, 0.12, 0.08), angle_deg, origin=(0, 0))      # the lobes' footprint
    g = kiss_section(angle_deg)
    assert g.is_valid
    return stack_of([blk] * 2 + [g] * 2 + [blk] * 2, h, name="SYNTH_kiss")


def recut_of(mesh, prof):
    back = reload(S.stl_bytes(mesh))
    return S.stack_from_mesh(back, prof, target_height_mm=float(back.extents[2])), back


def test_the_kissing_lobes_reproduce_the_old_fault(monkeypatch):
    """Without the hairline opening / closing (the v1.1 F2 mesh), the re-cut of a kissing layer comes back wrong — the
    fixture reproduces the layer 204 (−45 % there)."""
    prof = PROFILES["300@40"]()
    monkeypatch.setattr(S, "MESH_HAIRLINE_MM", 0.0)
    monkeypatch.setattr(S, "MESH_MIN_EDGE_MM", 0.0)
    worst = 0.0
    for ang in KISS_ANGLES:
        st = kiss_stack(ang, prof)
        st2, _ = recut_of(S.stack_to_mesh(st, per_body=True, profile=prof), prof)
        g = st.sections[2]
        worst = max(worst, max(abs(st2.sections[k].area - g.area) / g.area for k in (2, 3)))
    assert worst > 0.2, worst


@pytest.mark.parametrize("angle", KISS_ANGLES)
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_a_kissing_section_exports_to_a_mesh_that_reopens_like_the_design(angle, prof_key, tmp_path):
    from ajslice.pipeline import slice_stl
    prof = PROFILES[prof_key]()
    st = kiss_stack(angle, prof)
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    st2, back = recut_of(m, prof)
    tenth = 0.1 * float(prof.line_width_mm)
    assert st2.n_layers == st.n_layers
    assert S.recut_off_layers(st, st2, prof) == []                    # no piece thicker than a tenth of a trace
    for k in range(st.n_layers):
        a = S.layer_geometry(st, k)
        assert abs(st2.sections[k].area - a.area) <= tenth * a.length * 0.01, k     # the same area (≪ L/10 · outline)
    rep = S.mesh_report(back)
    assert (rep["bodies"], rep["zero_volume_shells"], rep["open_shells"], rep["inside_out"]) == (1, 0, 0, 0), rep
    p = tmp_path / "kiss.stl"
    p.write_bytes(S.stl_bytes(m))
    res = slice_stl(str(p), prof, target_height_mm=float(back.extents[2]))         # The reopen → Slice
    assert S.fail_layers_of_statuses(H.layer_status_for(res)["statuses"]) == fails_of(st, prof) == set()
    chk = S.check_written_mesh(m, st, prof)
    assert chk["ok"], {k: v for k, v in chk.items() if k != "mesh"}


def test_regularize_section_moves_nothing_but_the_hairline():
    g = kiss_section(17.6)
    r = S.regularize_section(g)
    assert r.is_valid and len(S._polygons_of(r)) == 1                  # the 3.5 nm gap is closed: one part
    d = shapely.symmetric_difference(g, r)
    assert d.area <= 3.6e-6 * 0.17                                     # the 3.5 nm gap along its 160 µm edge: 0.56 µm²
    assert d.buffer(-S.MESH_HAIRLINE_MM, quad_segs=2).is_empty          # nothing thicker than the 50 nm it closes
    plain = box(0, 0, 0.1, 0.05).union(Point(0.1, 0.025).buffer(0.02))
    assert shapely.symmetric_difference(plain, S.regularize_section(plain)).area < 1e-12


# --------------------------------------------------------------------------- #
# every mesh is checked before it is written — the exact one too
# --------------------------------------------------------------------------- #
def block_stack(prof, n: int = 12) -> SectionStack:
    h = float(prof.layer_height_mm)
    return stack_of([box(-0.1, -0.08, 0.1, 0.08)] * n, h, name="SYNTH_block")


def test_the_exact_mesh_is_rechecked_and_a_failing_one_is_never_written(monkeypatch, tmp_path):
    """`verified_mesh` returned the 10 nm mesh without re-checking it.  Here the reopen reports a FAIL at every
    tolerance, the exact one and the repaired ones included: Export writes no STL and says why; `save_candidate`
    (the CLI) writes no STL — v1.6 (D4): it writes the .lsp, the plan and the summary, which says why."""
    from ajslice.gui import design as D
    from ajslice.gui.export import design_stl
    from ajslice.optimize.candidates import candidate_stl_bytes, save_candidate
    prof = PROFILES["300@40"]()
    st = block_stack(prof)
    data, note = design_stl(candidate(st, prof))                       # the control: it passes, checked
    assert data and note == "1 body"
    seen = []

    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the fake takes it and, as before, makes every mesh reopen with a FAIL on layer 5
    def fake(mesh, profile, known=None):
        rep = mesh.metadata["mesh_report"]
        seen.append((rep["section_tol_mm"], tuple(rep.get("repaired_layers") or ())))
        return {5}
    monkeypatch.setattr(S, "reopen_fail_layers", fake)
    c = candidate(st, prof)
    data, note = design_stl(c)
    assert data is None and note.startswith("the design STL is not written") and "FAIL" in note, note
    assert seen[0][0] == S.MESH_TOL_MM and not seen[0][1]               # the exact mesh WAS checked …
    assert any(rep for _t, rep in seen) and {4, 5, 6} <= set(seen[-1][1])   # … then the layers rebuilt, checked again
    with pytest.raises(S.ExportRefused):
        D.design_mesh(c)                                               # remembered: no second run, no mesh
    with pytest.raises(S.ExportRefused):
        candidate_stl_bytes(candidate(st, prof))
    out = tmp_path / "saved"
    paths = save_candidate(candidate(st, prof), out)                   # D4 (v1.6): the design, without its STL
    assert "stl" not in paths and not any(p.suffix == ".stl" for p in out.iterdir())   # no failing STL on disk
    import json
    assert "FAIL" in json.loads(paths["summary_json"].read_text(encoding="utf-8"))["stl_refused"]


def test_a_coarse_mesh_is_rebuilt_exact_where_it_fails_and_checked_again(monkeypatch):
    """The coarse meshes FAILed a few layers, so the whole design went to 10 nm (146 MB for the LFP
    jointed manta).  Now only the failing layers (± 1) are rebuilt exact; the rest stays coarse; the file is checked
    again — for real here (the spy only makes layer 3 FAIL while it is coarse)."""
    prof = PROFILES["300@40"]()
    st = block_stack(prof)
    monkeypatch.setattr(S, "MESH_MAX_COORDS", 2)                         # the coarsest tolerance first
    seen = []
    real = S.reopen_fail_layers

    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the spy takes it and hands it on to the real check
    def spy(mesh, profile, known=None):
        rep = mesh.metadata["mesh_report"]
        t3 = (rep.get("layer_tol_mm") or {}).get(3, rep["section_tol_mm"])
        seen.append((rep["section_tol_mm"], t3))
        return {3} if t3 > 2 * S.MESH_TOL_MM else real(mesh, profile, known)
    monkeypatch.setattr(S, "reopen_fail_layers", spy)
    m = S.verified_mesh(st, prof)
    assert seen == [(1e-3, 1e-3), (1e-3, S.MESH_TOL_MM)]
    rep = m.metadata["mesh_report"]
    assert rep["section_tol_mm"] == 1e-3 and sorted(rep["layer_tol_mm"]) == [2, 3, 4]
    assert rep["verified"].startswith("reopened") and "3 layer(s) at 0.01 µm" in rep["verified"]


def test_step_safe_cuts_only_the_steps_the_design_does_not_have():
    """A simplified outline that sticks out farther than dz / tan(θc) over the layer below where the design does not
    loses that sliver; a step the design has itself is kept (v1.1 fix round 2, F3: the LFP jointed manta FAILed
    155 layers on reopen at 1 µm without it, 0 with it and its small parts exact)."""
    prof = PROFILES["300-LFP@55"]()
    st = block_stack(prof, 4)
    lim = S.step_limit_mm(st, prof)
    assert lim == pytest.approx(0.002 / np.tan(np.radians(55.0)))
    below = box(0.0, 0.0, 0.1, 0.1)
    design = box(0.0, 0.0, 0.1 + 0.98 * lim, 0.1)                   # the design's own step: 98 % of the limit
    tipped = box(0.0, 0.0, 0.1 + 0.98 * lim + 5e-4, 0.1)             # simplified 0.5 µm further out: past it
    out = S.step_safe(tipped, design, below, below, lim)
    assert out.bounds[2] == pytest.approx(0.1 + lim, abs=1e-6)       # cut back to the limit, no further
    assert S.step_safe(design, design, below, below, lim) is design   # nothing to cut
    wide = box(0.0, 0.0, 0.13, 0.1)                                    # the design itself steps 30 µm out (a WARN)
    assert S.step_safe(wide, wide, below, below, lim) is wide


# --------------------------------------------------------------------------- #
# clean shells: bodies only, closed, outward; a void is part of its body
# --------------------------------------------------------------------------- #
def _designs(prof) -> dict:
    h = float(prof.layer_height_mm)
    ring = box(-0.15, -0.1, 0.15, 0.1).difference(box(-0.05, -0.04, 0.05, 0.04))
    full = box(-0.15, -0.1, 0.15, 0.1)
    hollow = [full] * 4 + [ring] * 8 + [full] * 4                     # a closed void (a hollow support's cavity)
    two = [Point(0, 0).buffer(0.2 - 0.001 * k, quad_segs=32).union(box(0.32, -0.1, 0.52, 0.1)) for k in range(30)]
    tiny = [MultiPolygon([box(-0.2, -0.1, 0.2, 0.1), box(0.3, 0.0, 0.33, 0.03)])] * 3 + [box(-0.2, -0.1, 0.2, 0.1)] * 9
    dx, dy = 0.0123, -0.0071
    noisy_body = shapely.Polygon(box(-0.2 + dx, -0.15 + dy, 0.2 + dx, 0.15 + dy).exterior,
                                 [Point(dx, dy).buffer(0.05, 32).exterior.coords,
                                  [(0.12 + dx, 0.08 + dy), (0.12 + dx + 1e-5, 0.08 + dy), (0.12 + dx, 0.08 + dy + 1.4e-6)]])
    noisy = [MultiPolygon([noisy_body, box(0.3 + dx, 0.3 + dy, 0.3 + dx + 7e-4, 0.3 + dy + 7e-4)])] * 12
    strut = PillarSpec(id="strut1", k0=0, centers=[(0.3 + 0.002 * k, 0.0) for k in range(20)], radius_mm=0.012)
    pillars = [box(-0.15, -0.1, 0.15, 0.1)] * 20
    kiss = list(kiss_stack(68.7, prof).sections)
    return {"hollow": (stack_of(hollow, h, "SYNTH_hollow"), 1, 1), "two_bodies": (stack_of(two, h, "SYNTH_two"), 2, 0),
            "small_body": (stack_of(tiny, h, "SYNTH_small"), 2, 0), "noise": (stack_of(noisy, h, "SYNTH_noise"), 1, 0),
            "strut": (stack_of(pillars, h, "SYNTH_strut", [strut]), 2, 0), "kiss": (stack_of(kiss, h, "SYNTH_kiss"), 1, 0)}


@pytest.mark.parametrize("prof_key", list(PROFILES))
@pytest.mark.parametrize("which", ["hollow", "two_bodies", "small_body", "noise", "strut", "kiss"])
def test_every_synthetic_design_stl_is_closed_outward_and_noise_free(which, prof_key):
    from ajslice.gui import design as D
    from ajslice.gui.export import design_stl
    prof = PROFILES[prof_key]()
    st, n_bodies, n_voids = _designs(prof)[which]
    data, note = design_stl(candidate(st, prof))
    assert data is not None, note
    back = reload(data)
    rep = S.mesh_report(back)
    assert rep["zero_volume_shells"] == 0 and rep["open_shells"] == 0 and rep["inside_out"] == 0, rep
    assert (rep["bodies"], rep["voids"]) == (n_bodies, n_voids), rep
    sh = S.mesh_shells(back)
    assert all(s["closed"] and s["kind"] in ("body", "void") for s in sh["shells"])
    assert all(s["volume"] > 0 for s in sh["shells"] if s["kind"] == "body")              # outward
    assert all(s["body"] >= 0 for s in sh["shells"] if s["kind"] == "void")                # a void inside its body
    assert back.is_winding_consistent
    assert D.n_shells(back) == n_bodies and note.startswith(f"{n_bodies} bod"), note
    if n_voids:
        assert f"with {n_voids} closed void" in note


def test_a_noise_shell_never_takes_the_voids_with_it():
    """F2 dropped noise shells with `Manifold.compose` of the parts kept — which silently drops every inside-out part:
    one noise shell next to a hollow support filled all its closed voids in the STL (Benchy 300-LFP preserve, ours)."""
    import manifold3d as m3
    prof = PROFILES["300@40"]()
    st = block_stack(prof, 4)
    lim = S.noise_limits(st, prof)
    big = m3.Manifold.cube([0.4, 0.4, 0.2], center=True) - m3.Manifold.cube([0.1, 0.1, 0.05], center=True)
    speck = m3.Manifold.cube([2e-4, 2e-4, 2e-4]).translate([0.5, 0.0, 0.0])     # 8e-12 mm³: noise
    V, F = S._manifold_mesh(m3, big + speck, st, lim, {"section_tol_mm": S.MESH_TOL_MM})
    sh = S.mesh_shells(trimesh.Trimesh(V, F, process=False))
    assert sorted(x["kind"] for x in sh["shells"]) == ["body", "void"]
    void = next(x for x in sh["shells"] if x["kind"] == "void")
    assert sh["bodies"][0]["voids"] == 1 and void["volume"] == pytest.approx(-0.1 * 0.1 * 0.05, rel=1e-4)


def test_bodies_of_counts_bodies_by_volume_and_containment():
    import manifold3d as m3
    from ajslice.gui import design as D

    def tm(man):
        mm = man.to_mesh()
        return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))
    big = m3.Manifold.cube([0.4, 0.4, 0.2], center=True)
    void = m3.Manifold.cube([0.1, 0.1, 0.05], center=True)
    hollow = tm(big - void)
    lab, ids = D.bodies_of(hollow)
    assert ids == [0] and set(lab.tolist()) == {0} and D.n_shells(hollow) == 1        # 1 body, its void with it
    assert D.bodies_text(hollow) == "1 body, with 1 closed void inside"
    fine = m3.Manifold.sphere(0.2, 512)                                                # ~130 k faces
    small = m3.Manifold.cube([0.03, 0.03, 0.03]).translate([0.4, 0, 0])               # 12 faces: < 1 % of them
    two = tm(fine + small)
    lab, ids = D.bodies_of(two)
    assert ids == [0, 1] and D.n_shells(two) == 2 and (lab == 1).sum() == 12           # the small one is a body
    assert D.bodies_text(two) == "2 bodies, each its own shell"
    fc, legend = D.body_face_rgba(two, "dark")
    assert fc is not None and [e[2] for e in legend] == ["body 1", "body 2"]
    three = tm((big - void - void.translate([0.12, 0.12, 0.0])) + small.translate([0.2, 0.0, 0.0]) + small.translate(
        [0.6, 0.0, 0.0]))
    assert D.n_shells(three) == 3 and D.bodies_text(three) == "3 bodies, each its own shell, with 2 closed voids inside"


# --------------------------------------------------------------------------- #
# the low-poly Solid body keeps the design's material
# --------------------------------------------------------------------------- #
def link_pair_with_island(prof) -> tuple:
    """Two links 24 µm apart (fused by the Solid body), a 20 µm island 10 µm off one link's side on layers 20–39 (in
    its layers a part of its own) and a 20 µm post on top (layers 60–89: the design's height).  The old low-poly
    surface shaved the island to 81 % and dropped the post (2 layers lower) at preset 300 (ours)."""
    h = float(prof.layer_height_mm)
    a, b = box(-0.42, -0.15, -0.012, 0.15), box(0.012, -0.15, 0.42, 0.15)
    island, post = box(0.43, -0.02, 0.45, 0.0), box(0.30, 0.06, 0.32, 0.08)
    secs = ([shapely.union(a, b)] * 20 + [shapely.union_all([a, b, island])] * 20 + [shapely.union(a, b)] * 20
            + [post] * 30)
    return stack_of(secs, h, name="SYNTH_lp"), island, post


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_the_lowpoly_solid_body_keeps_the_island_and_the_height(prof_key):
    from ajslice.optimize import metrics as M
    from ajslice.optimize.lowpoly import lowpoly_rigid
    prof = PROFILES[prof_key]()
    st, island, post = link_pair_with_island(prof)
    out, rep = lowpoly_rigid(st, prof)
    tenth = 0.1 * float(prof.line_width_mm)
    for k in range(st.n_layers):                                     # every layer covers the design's material
        d, g = S.layer_geometry(st, k), S.layer_geometry(out, k)
        assert not g.is_empty and d.difference(g.buffer(tenth)).area < 1e-12, k
    for k in range(20, 40):
        assert island.difference(S.layer_geometry(out, k)).area < 1e-12, k
    top = max(k for k, s in enumerate(out.sections) if s is not None and not s.is_empty)
    assert top == st.n_layers - 1 and post.difference(out.sections[top]).area < 1e-12     # the height is kept
    assert M.bodies(out) == 1                                                             # one body
    assert fails_of(out, prof) == set()                                                    # and it prints
    assert rep.params["design_kept"]["layers"] >= 1


# --------------------------------------------------------------------------- #
# the Export sheet: a refused STL is said, never written
# --------------------------------------------------------------------------- #
pytest.importorskip("PySide6")
from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def test_the_export_sheet_says_why_and_writes_no_failing_stl(win, monkeypatch):
    prof = H.build_profile(300, {})
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    st = block_stack(prof, 20)
    c = candidate(st, prof, ops=[OpReport(op="widen_below")])
    # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for the
    # very same input); the fake takes it and, as before, makes every mesh reopen with a FAIL
    monkeypatch.setattr(S, "reopen_fail_layers", lambda mesh, profile, known=None: {7})
    win.install_candidate(c)
    settle(win)
    win.open_export()
    xs = win._export_sheet
    assert xs.r_stl is not None
    assert wait(lambda: xs.bundle is not None and xs.stl_done, 300)
    assert xs.stl is None and not xs.r_stl.btn.isEnabled()
    assert "not written" in xs.r_stl.what.text() and "FAIL" in xs.r_stl.what.text()
    xs.b_all.click()
    pump(0.2)
    names = sorted(p.name for p in Path(win.dialogs.folder_path).iterdir())
    stem = c.result.plan.name
    assert f"{stem}.lsp" in names and not any(n.endswith(".stl") for n in names), names
    win.dialogs.ask = lambda *a: "discard"
