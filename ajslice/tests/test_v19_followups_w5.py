"""Tartnik 1.9 follow-ups (rows W25 and W22, and five carried items), at preset 300 and at preset 300-LFP.

* W25 — the optimizer's own views of a layer see the slicer's ring rule (one body only): a ring narrower than one
  trace between a hole and the island in it is printed over only when the island is the same body as the part round
  it (`optimize.skeleton.ring_gaps`, the slicer's own `close_subtrace_rings` on its own polygons). `support_below`
  stands the layer above on such a ring as the SUPPORT check does (nothing added under a lid over it); a ring between
  two bodies is left open. The rule module's `closing_gaps` gains the same body test (`closing_gaps_stack`).
* W22 — the offer gate's slice stands for the STL check's reopen slice ONLY when the re-cut is exactly the input the
  gate sliced (`stack.slice_input_key`); any other input is sliced again.
* Carried: 1. the joint texts name the ink as the preset does, never "ceramic"; 2. a model made in the window and never
  saved slices; 3. the cone warning reads a fitted preset's short-stroke threshold (and says so), and a fitted sheet's
  lean rows widen the pillar growth range; 4. the Echem pillar thickness reads the printed layer count with the deposit
  switch on; 5. projects and undo keep the optimizer's *Same designs on any computer* and the parametric result.

Every shape, plan, sheet and mesh here is SYNTHETIC (built in the test); every number is the software's own.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import dataclasses
import json
import zipfile

import pytest
import shapely
import shapely.affinity
import trimesh
from shapely.geometry import box

from ajslice import model as M
from ajslice.model import BuildPlan, PathFeature, ProcessProfile
from ajslice.optimize import skeleton as SK
from ajslice.optimize import stack as S
from ajslice.optimize.contracts import SectionStack

try:                                                   # the offscreen window's fixtures (the GUI test at the end)
    from .test_gui_app import qapp, win  # noqa: F401
except ImportError:                                    # pragma: no cover - a build without Qt
    pass

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]
SHARED_WINDOW = True


def _prof(preset: str, **kw) -> ProcessProfile:
    """Preset 300 with the values the user types (30 µm, 2 µm, 40°); 300-LFP as the table holds it."""
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0, **kw)
    return ProcessProfile.from_nozzle(preset, **kw)


def _ring_stack(prof, *, floor: int = 5, ring: int = 20, lid: int = 5) -> SectionStack:
    """A 400 µm square frame round a 200 µm hole with a 180 µm post in it: a ring 10 µm wide on each side (under the
    30 µm min trace of both presets). With a floor (and a lid) the post is one body with the frame; with neither, two
    bodies standing apart on the substrate."""
    outer, hole, post = box(-0.2, -0.2, 0.2, 0.2), box(-0.1, -0.1, 0.1, 0.1), box(-0.09, -0.09, 0.09, 0.09)
    secs = [outer] * floor + [shapely.union_all([outer.difference(hole), post])] * ring + [outer] * lid
    h = float(prof.layer_height_mm)
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * h for k in range(len(secs))], layer_height_mm=h,
                        name="SYNTH_ring")


# --------------------------------------------------------------------------- #
# W25: the optimizer's views and the ring rule (one body only)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_ring_gaps_are_the_slicers_rings_of_one_body_only(preset):
    from ajslice.pipeline import slice_sections
    from ajslice.rules import morph as MO
    prof = _prof(preset)
    one, two = _ring_stack(prof), _ring_stack(prof, floor=0, lid=0)
    rg1, rg2 = SK.ring_gaps(one.sections, prof), SK.ring_gaps(two.sections, prof)
    ring_ks = set(range(5, 25))
    assert {k for k, g in enumerate(rg1) if not g.is_empty} == ring_ks
    assert all(g.area == pytest.approx(0.2 ** 2 - 0.18 ** 2) for k, g in enumerate(rg1) if k in ring_ks)
    assert all(g.is_empty for g in rg2)                                   # two bodies: nothing is printed over
    # the slicer agrees: one polygon on a ring layer of one body (the post joined), two for two bodies
    r1, r2 = slice_sections(one, prof), slice_sections(two, prof)
    assert len(r1.plan.layers[10].polygons) == 1 and len(r2.plan.layers[3].polygons) == 2
    # the rule module (shapely alone) with the body test gives the same rings; without it, it closes the two-body one
    q, e = 8, 1e-14
    m1 = MO.closing_gaps_stack([SK.section_parts(s) for s in one.sections], prof.min_trace_mm, quad_segs=q,
                               area_eps=e)
    m2 = MO.closing_gaps_stack([SK.section_parts(s) for s in two.sections], prof.min_trace_mm, quad_segs=q,
                               area_eps=e)
    assert {k for k, g in enumerate(m1) if g is not None} == ring_ks
    assert all(m1[k].symmetric_difference(rg1[k]).area < 1e-12 for k in ring_ks)
    assert all(g is None for g in m2)
    alone = [MO.closing_gaps(SK.section_parts(s), prof.min_trace_mm, quad_segs=q, area_eps=e) for s in two.sections]
    assert sum(g is not None for g in alone) == 20                        # one layer alone has no body test


@pytest.mark.parametrize("preset", PRESETS)
def test_support_below_stands_a_lid_on_a_ring_of_one_body(preset, monkeypatch):
    """The lid over a ring of one body: the slicer prints the ring over and its SUPPORT check holds the lid (0 FAIL);
    the optimizer's view now does too and adds nothing. With the old view (no rings) it filled the ring with
    material the slicer prints over anyway."""
    from ajslice.pipeline import slice_sections
    from ajslice.services import helpers as H
    prof = _prof(preset)
    st = _ring_stack(prof)
    assert "fail" not in H.layer_status_for(slice_sections(st, prof))["statuses"]
    _new, added = SK.support_below(st.sections, prof)
    assert sum(added) == pytest.approx(0.0, abs=1e-12)
    monkeypatch.setattr(SK, "ring_gaps", lambda secs, p: [S.EMPTY] * len(secs))
    _new0, added0 = SK.support_below(st.sections, prof)
    assert sum(added0) > 1e-3 * (0.2 ** 2 - 0.18 ** 2)                    # (ours: 0.0076 / 0.016 mm² at 300 / LFP)


# --------------------------------------------------------------------------- #
# W22: the gate's verdict for the STL check, the same input only
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_the_gates_verdict_is_reused_only_for_exactly_the_same_input(preset, monkeypatch):
    from ajslice import pipeline
    from ajslice.services import helpers as H
    prof = _prof(preset)
    st = _ring_stack(prof)
    res = pipeline.slice_sections(st, prof)
    fails = S.fail_layers_of_statuses(H.layer_status_for(res)["statuses"])
    known = (S.slice_input_key(st, prof), tuple(sorted(fails)))
    calls = []
    real = pipeline.slice_sections
    monkeypatch.setattr(pipeline, "slice_sections", lambda *a, **k: calls.append(1) or real(*a, **k))
    same = SectionStack(sections=[shapely.from_wkb(shapely.to_wkb(g)) for g in st.sections], z_mm=list(st.z_mm),
                        layer_height_mm=st.layer_height_mm, name=st.name, meta=dict(st.meta))
    assert S.known_fail_layers(same, prof, known) == set(fails)           # the same content: the verdict stands
    moved = list(same.sections)
    moved[12] = shapely.affinity.translate(moved[12], 1e-7, 0.0)          # one layer moved by 0.1 nm
    for other, p in ((dataclasses.replace(same, sections=moved), prof),
                     (dataclasses.replace(same, meta={"source": "elsewhere"}), prof),
                     (same, dataclasses.replace(prof, clearance_um=float(prof.clearance_um) + 1.0))):
        assert S.known_fail_layers(other, p, known) is None              # anything else: sliced again
    # through the reopen check: an exact re-cut reuses it (no slice), any other re-cut is sliced
    monkeypatch.setattr(S, "reopen_stack", lambda mesh, p: same)
    mesh = trimesh.creation.box(extents=(0.4, 0.4, 0.06))
    calls.clear()
    assert S.reopen_fail_layers(mesh, prof, known) == set(fails) and not calls
    assert "offer gate" in mesh.metadata["mesh_report"]["reopen_reused"]
    monkeypatch.setattr(S, "reopen_stack", lambda mesh, p: dataclasses.replace(same, sections=moved))
    assert S.reopen_fail_layers(trimesh.creation.box(extents=(0.4, 0.4, 0.06)), prof, known) is not None and calls


@pytest.mark.parametrize("preset", PRESETS)
def test_a_real_mesh_recut_is_not_the_gates_input_and_is_checked_as_before(preset):
    """The mesh the STL holds is re-cut from float32 triangles: not the plain stack the gate sliced, so the check
    slices it as always (the verdict is its own)."""
    from ajslice import pipeline
    from ajslice.services import helpers as H
    prof = _prof(preset)
    h = float(prof.layer_height_mm)
    secs = [box(-0.15 + 0.0005 * k, -0.15, 0.15, 0.15) for k in range(30)]  # a block stepping 0.5 µm a layer
    st = SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(30)], layer_height_mm=h, name="SYNTH_lean")
    flat = S.plain_stack(st, prof)
    fl = S.fail_layers_of_statuses(H.layer_status_for(pipeline.slice_sections(flat, prof))["statuses"])
    known = (S.slice_input_key(flat, prof), tuple(sorted(fl)))
    m = S.verified_mesh(st, prof, design_fails=set(fl), known=known)
    assert "reopen_reused" not in m.metadata["mesh_report"] and m.metadata["mesh_report"].get("verified")
    assert S.known_fail_layers(S.reopen_stack(m, prof), prof, known) is None


# --------------------------------------------------------------------------- #
# carried 1: the ink as the preset names it
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS + [pytest.param("300-NMC", id="p300NMC")])
def test_the_joint_texts_name_the_ink_as_the_preset_does(preset):
    from ajslice.optimize.joints import ink_words, joint_gap_mm, material_note, material_text
    p = _prof(preset)
    want = {"300": "the ink of preset 300", "300-LFP": "LFP ink", "300-NMC": "NMC ink"}[preset]
    assert ink_words(p) == want
    said = [material_text("ceramic", p), material_note("ceramic", p), joint_gap_mm(p, "ceramic")[1]]
    assert material_text("ceramic", p).startswith(want) and want in joint_gap_mm(p, "ceramic")[1]
    assert not any("ceramic" in t for t in said), said
    assert material_text("metal", p) == "movable (metal)" and "(metal)" in joint_gap_mm(p, "metal")[1]


# --------------------------------------------------------------------------- #
# carried 2: a model made in the window and never saved slices
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_a_never_saved_model_is_written_for_its_slice(preset, tmp_path):
    import shutil
    from ajslice.gui.slice_controller import slice_source
    from ajslice.gui.stl_panel import memory_model
    from ajslice.services import helpers as H
    prof = _prof(preset)
    mesh = trimesh.creation.box(extents=(0.4, 0.4, 0.06))
    m = memory_model(mesh, "SYNTH_made_here")
    assert not m.path.is_file()                                           # its path is only its name
    path, folder = slice_source({"path": str(m.path), "src_model": m})
    try:
        assert folder is not None and path.is_file() and path.parent == folder
        back = trimesh.load(str(path), force="mesh")
        assert len(back.faces) == len(mesh.faces) and back.bounds == pytest.approx(mesh.bounds, abs=1e-6)
        out = H.run_pipeline(path, prof, target_height_mm=0.06, passes=1, cal_box_mm=None, name="SYNTH_made_here",
                             source_name=m.disp, workers=1)
        assert not out.errors and out.plan is not None and out.plan.n_layers > 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    # a model read from a file is sliced from that file, as before (nothing written)
    f = tmp_path / "SYNTH_box.stl"
    mesh.export(str(f))
    from ajslice.gui.stl_panel import load_model
    fm = load_model(str(f))
    assert slice_source({"path": str(f), "src_model": fm}) == (f, None)


# --------------------------------------------------------------------------- #
# carried 3: the cone warning's threshold and the lean rows' growth
# --------------------------------------------------------------------------- #
def _stroke_plan(p, n_layers: int = 30, length_mm: float = 0.1) -> BuildPlan:
    plan = BuildPlan(name="SYNTH_stroke", profile=p)
    for k in range(n_layers):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(0.0, 0.0), (length_mm, 0.0)], bulges=[0.0, 0.0],
                                      closed=False, layer_name="PATH", id=f"S_{k}"))
    return plan


@pytest.mark.parametrize("preset", PRESETS)
def test_the_cone_warning_reads_a_fitted_presets_threshold_and_says_so(preset, monkeypatch):
    from ajslice.slicer import short_stroke as SS
    p = _prof(preset)
    assert p.short_stroke_bead_widths is None and "short_stroke_bead_widths" not in M.profile_asdict(p)
    ratios = [(0.1 + M.bead_width_at_mm(p, n)) / M.bead_width_at_mm(p, n) for n in range(1, 31)]
    base = SS.check_short_strokes(_stroke_plan(p))
    assert (len(base) == 1) == (min(ratios) < SS.SHORT_STROKE_BEAD_WIDTHS)
    for f in base:
        assert "[ASSUMED]" in f.message and f.ajslice_short_basis == "registered"
    lo = dataclasses.replace(p, short_stroke_bead_widths=round(min(ratios) * 0.9, 3))
    hi = dataclasses.replace(p, short_stroke_bead_widths=round(max(ratios) * 1.1, 3))
    assert SS.check_short_strokes(_stroke_plan(lo)) == []
    got = SS.check_short_strokes(_stroke_plan(hi))
    assert len(got) == 1 and got[0].ajslice_short_basis == "preset"
    assert "the preset's fitted short-stroke threshold" in got[0].message and "[ASSUMED]" not in got[0].message
    assert f"shorter than {hi.short_stroke_bead_widths:g} bead widths" in got[0].message
    # a preset whose calibration record holds the threshold gives it to its profile (written profiles name it)
    entry = json.loads(json.dumps(M.NOZZLE_PRESETS[p.nozzle_um]))
    entry.setdefault("calibration", {})["short_stroke"] = {"threshold_um": 300.0, "bead_widths": 2.4}
    monkeypatch.setitem(M.NOZZLE_PRESETS, "SYNTH-SS", entry)
    q = ProcessProfile.from_nozzle("SYNTH-SS")
    assert q.short_stroke_bead_widths == 2.4 and M.profile_asdict(q)["short_stroke_bead_widths"] == 2.4
    from ajslice.multimat import _profile_from_entry
    assert _profile_from_entry("SYNTH-SS", entry).short_stroke_bead_widths == 2.4


@pytest.mark.parametrize("preset", PRESETS)
def test_a_fitted_sheets_lean_rows_widen_the_pillar_growth_range(preset):
    from ajslice import calibration as C
    from .test_v19_coupon_rev2 import GROWTH, _filled_rev2
    pre = 300 if preset == "300" else preset                               # (that module's preset ids)
    _f, rows = _filled_rev2(pre)
    res = C.fit(rows)
    without = C.fit([r for r in rows if not C.rev2_row(r["feature_id"], r["group"])])
    g, g0 = res.growth_range["pillar"], without.growth_range["pillar"]
    assert g.typical == g0.typical and g.slope == g0.slope                  # the preset's own value unchanged
    assert g.low == pytest.approx(min(GROWTH.values())) and g.high == pytest.approx(max(GROWTH.values()))
    assert [pt[0] for pt in g.points[-2:]] == ["X1s0", "X2s0"] and "X1s0, X2s0" in g.note
    e = C.preset_table(res, pre, preset_id="SYNTH-R2", ink="SYNTH", when="2026-12-13")["presets"]["SYNTH-R2"]
    rec = e["calibration"]["growth_range_um"]["pillar"]
    assert rec["low"] == pytest.approx(min(GROWTH.values())) and rec["high"] == pytest.approx(max(GROWTH.values()))
    assert M.growth_low_from_entry(e)["pillar"]["low"] == pytest.approx(min(GROWTH.values()))
    assert M.short_stroke_from_entry(e) == pytest.approx(res.short_stroke_bead_widths)


# --------------------------------------------------------------------------- #
# carried 4: the Echem pillar's thickness with the deposit switch on
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_echem_pillar_thickness_reads_the_printed_layers(preset):
    from ajslice import generators as G
    from ajslice.echem.design import describe
    from ajslice.echem.diffusion import design_layers
    for on in (False, True):
        p = _prof(preset, deposit_from_bead_width=on)
        grid = G.pillar_grid(p, 20, 0.3, 2, col_angles_deg=[90.0, 90.0])
        lay = design_layers(grid, p)
        n = len(lay["geoms"])
        assert len(lay["z_um"]) == n + 1
        t = (describe(grid, p, layers=lay).get("metrics") or {}).get("constants", {}).get("thickness_um")
        t = t[0] if isinstance(t, (list, tuple)) else t
        assert on == M.deposit_reads_bead_width(p) or not p.line_width_um
        assert t == pytest.approx(2.0 * (p.line_width_at_um(n) if M.deposit_reads_bead_width(p) else p.arc_diameter_um))


# --------------------------------------------------------------------------- #
# carried 5: projects and undo (offscreen GUI)
# --------------------------------------------------------------------------- #
def _project_json(path) -> dict:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("project.json"))


def test_projects_and_undo_keep_the_optimizer_box_and_the_parametric_result(win):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from ajslice.gui import undo as U
    from ajslice.gui.optimizer import WORK_BUDGET_TEXT
    from .test_gui_app import pump, settle, wait
    # the box: off by default, a click is an undo step, undo / redo put it back
    win._ensure_opt_sheet()
    box_ = win._opt_sheet.work_budget
    assert not box_.isChecked() and U.optimizer_state(win) == {"work_budget": False}
    win._opt_sheet.open_sheet()
    pump(0.05)
    QTest.mouseClick(box_, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(8, box_.height() // 2))                     # on its tick box
    pump(0.1)
    assert box_.isChecked() and win.undo.stack.undo_text() == f"{WORK_BUDGET_TEXT} on"
    win.do_undo()
    assert not box_.isChecked()
    win.do_redo()
    assert box_.isChecked() and U.key_label("optimizer.work_budget", win) == WORK_BUDGET_TEXT
    win._opt_sheet.close_sheet()
    # a parametric result: saved as how it was made, made again when the project opens (fresh: Export… offered)
    win.set_source("param")
    win.struct_card.kind.set_current("wavy", emit=True)
    pump(0.02)
    win.generate()
    settle(win)
    assert win.param_fresh()
    plan0 = win.param_result().plan
    assert win.save_project_as()
    proj = win.project_path
    data = _project_json(proj)
    assert data["optimizer"] == {"work_budget": True}
    assert data["param_result"]["args"]["kind"] == "wavy" and len(data["param_result"]["inputs"]) == 5
    box_.setChecked(False)
    win._clear_plan("param")
    assert win.param_result() is None
    win.open_project(proj)
    assert wait(lambda: not win._g3_loading and win.param_result() is not None and not win.bg.busy("generate"), 90)
    settle(win)
    assert box_.isChecked() and win.param_fresh()
    assert win.param_result().plan.n_layers == plan0.n_layers and len(win.param_result().plan.paths) == \
        len(plan0.paths)
    assert win.inspector.action.primary.text() == "Export…"
    # off: the project does not name the box (as before)
    box_.setChecked(False)
    assert win.save_project()
    assert "optimizer" not in _project_json(proj)
