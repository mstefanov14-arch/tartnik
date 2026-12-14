"""
Blind QA v1.1 (QA1, 2026-11-02) — Mike's seven v1.0.0 test notes (docs/MIKE_TESTING_2026-11-01.md, PLAN_v1.1 §0/§1/§4)
checked the way he uses the app, on SYNTHETIC fixtures only (built here in code, or the committed fixtures/…/synthetic
files). Nothing here reads or refers to a third-party model.

Profiles: Mike's header profile (preset 300: droplet 30 µm, layer 2 µm, critical 40°) and 300-LFP (55° [ASSUMED]).

1. Preview without saving: *Use this design* asks for no folder and writes nothing; New / Open / Close ask Export /
   Discard / Cancel; Export writes the .lsp, plan, summary AND the design's STL.
2. A chimney-like tube under a wider flat cap (a 90° overhang): every candidate 0 FAIL, the bore still open.
3. No optimized geometry FAILs in its own slice (an independent re-slice of every candidate); when nothing prints, the
   run says why and what could work; and no design element is lost without saying so (a cabin's windows and door).
4. Watch it print: a labelled control in every view, 3D = 2D at every paint, Save as video (MP4 / GIF frame counts).
5. Pad layers: Pad_2D_4mm_x8 = 8 layers, each layer's spiral and outline start rotated (in the .lsp), 0 FAIL.
6. A scalloped rim: where the app's own diagnosis says a height keeps scallops, the optimizer redesigns them there.
7. A linked pair: exactly two outputs, "Jointed (N of M links move)" and "Solid body (links fused)", 0 FAIL; after
   Export → reload → re-cut the jointed bodies are still apart and the solid body is one body that still prints.
Phase 2: the lattice families (0 FAIL, struts ≥ θc, no WARN flood, log-pile not offered, the print-time warning) and
Calibrate from images (nothing written next to the images).

A test that shows a real defect is xfail with the reason (so the suite stays green and the defect stays visible).
Optimizer runs are cached per module (one run per fixture × profile × intent).
"""
from __future__ import annotations

import io
import math
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import trimesh  # noqa: E402

from ajslice.ui import _helpers as H  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OPT_SYN = REPO / "fixtures" / "optimizer" / "synthetic"
IMG_SYN = REPO / "fixtures" / "synthetic" / "images"
PROFILES = {"300@40": lambda: H.build_profile(300, {}), "300-LFP@55": lambda: H.build_profile("300-LFP", {})}
_RUNS: dict = {}


# --------------------------------------------------------------------------- #
# SYNTHETIC designs (built here; never a print, never a third-party model)
# --------------------------------------------------------------------------- #
def synth_chimney():
    """A tube Ø200 / bore Ø80 µm, 200 µm tall, under a cap Ø260 µm × 20 µm: a flat 30 µm jut in one layer (a 90°
    overhang, Mike's Benchy chimney at a printable size). Returns (mesh mm, height mm, bore radius mm)."""
    from trimesh.creation import annulus
    tube = annulus(r_min=0.040, r_max=0.100, height=0.200, sections=64)
    tube.apply_translation([0, 0, 0.100])
    cap = annulus(r_min=0.040, r_max=0.130, height=0.020, sections=64)
    cap.apply_translation([0, 0, 0.210])
    return trimesh.util.concatenate([tube, cap]), 0.220, 0.040


def synth_cabin():
    """A hollow cabin 600 × 400 × 340 µm (walls 60 µm, floor 40 µm) under a flat 40 µm roof: two windows straight
    through both long walls (seen from the side) and a door through both short walls (seen from the front). The flat
    roof over the cavity is what does not print; the windows and the door are design elements (Mike: openings, doors,
    windows are never deleted). Returns (mesh mm, height mm)."""
    import manifold3d as m3

    def bx(sx, sy, sz, cx, cy, cz):
        return m3.Manifold.cube([sx, sy, sz], center=True).translate([cx, cy, cz])
    shell = bx(0.6, 0.4, 0.34, 0, 0, 0.17) - bx(0.48, 0.28, 0.30, 0, 0, 0.15) + bx(0.6, 0.4, 0.04, 0, 0, 0.02)
    for hole in (bx(0.12, 0.6, 0.10, -0.15, 0, 0.18), bx(0.12, 0.6, 0.10, 0.15, 0, 0.18), bx(0.8, 0.10, 0.18, 0, 0, 0.13)):
        shell = shell - hole
    mm = shell.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts)), 0.340


def run(key: str, mesh, prof_key: str, intent: str, height_mm: float):
    """optimize() as the app's sheet calls it (the header profile, max width 8 mm), once per module."""
    from ajslice.optimize.candidates import _source_stack
    from ajslice.tests.test_v17_t3 import app_run, shared_name
    k = (key, prof_key, intent, round(height_mm, 6))
    if k not in _RUNS:
        prof = PROFILES[prof_key]()
    # 2026-11-14, T-d (process rule, design rule: a shared cached run; this file keeps its own mesh developer and
    # its own assertions): the run goes through the test cache (`test_v17_t3.app_run`); the cabin and the pin hinge
    # carry one shared label so that the files that optimize them with the same mesh, profile and options share
    # one stored result (was `optimize(…, name=key, …)` here, once per module)
        cands = app_run(mesh, prof, intent=intent, height_mm=height_mm, name=shared_name(key))
        orig = _source_stack(mesh, prof, height_mm, 8.0, key)[0]
        _RUNS[k] = (prof, orig, cands)
    return _RUNS[k]


def own_slice_fails(stack, prof) -> int:
    """FAIL layers in an independent re-slice of a design's own sections (pipeline.slice_sections)."""
    from ajslice.pipeline import slice_sections
    res = slice_sections(stack, prof)
    return int(H.status_counts(H.layer_status_for(res)["statuses"]).get("fail", 0))


def see_through(orig, cand, pitch_mm: float = 0.005) -> dict:
    """For each view (xz = looking along y, yz = looking along x): the original's see-through openings (background
    enclosed by the silhouette, ≥ 6 voxels of 5 µm) and the share of each that is still open in the candidate's
    silhouette on the same voxel frame."""
    from scipy import ndimage as ndi
    from ajslice.optimize.stack import voxel_frame, voxelize
    fr = voxel_frame([orig, cand], pitch_mm=pitch_mm)
    oa, ca = voxelize(orig, fr).occ, voxelize(cand, fr).occ
    out = {}
    for nm, ax in (("xz", 1), ("yz", 2)):
        so, sc = oa.any(axis=ax), ca.any(axis=ax)
        lab, n = ndi.label(~so)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
        kept = []
        for i in range(1, n + 1):
            if i in border:
                continue
            m = lab == i
            if m.sum() < 6:
                continue
            kept.append(round(float((m & ~sc).sum()) / float(m.sum()), 3))
        out[nm] = kept
    return out


def bore_open_share(orig, cand, r_mm: float) -> float:
    """The smallest share, over the layers whose original section has the bore, of the bore's area still empty in the
    candidate's section."""
    from shapely.geometry import Point
    bore = Point(0, 0).buffer(r_mm * 0.9, 64)
    worst = 1.0
    for k, sec in enumerate(orig.sections):
        if sec is None or sec.is_empty or k >= cand.n_layers:
            continue
        if sec.intersection(bore).area > 0.05 * bore.area:      # this layer is below the tube's base: no bore
            continue
        c = cand.sections[k]
        if c is None or c.is_empty:
            continue
        worst = min(worst, bore.difference(c).area / bore.area)
    return worst


# --------------------------------------------------------------------------- #
# note 1 — preview without saving (the real window, the REAL optimizer, SYNTHETIC mushroom)
# --------------------------------------------------------------------------- #
pytest.importorskip("PySide6")
from ajslice.tests.test_gui_app import load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401


def test_note1_use_writes_nothing_asks_nothing_and_export_writes_the_stl(win, tmp_path):
    """Mike: "Do I have to save a directory to preview the adjusted geometry? … I shouldnt have to save a permanent
    file until I do the last export." """
    from ajslice.gui.optimizer import candidate_fail_layers
    calls = []
    for name in ("folder", "save_path", "open_path"):
        fn = getattr(win.dialogs, name)
        setattr(win.dialogs, name, lambda *a, _fn=fn, _n=name: (calls.append(_n), _fn(*a))[1])
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    win.settings.set_values({"critical_angle_deg": 40.0, "droplet_um": 30.0, "layer_height_um": 2.0})
    load(win, OPT_SYN / "SYNTH_mushroom.stl")
    win.model_card.height.setValue(120.0)
    win.model_card._typed("height")
    settle(win)
    slice_and_wait(win)
    win.open_optimizer()
    sh = win._opt_sheet
    assert sh.prof_line.text() == "300 · droplet 30 µm · layer 2 µm · critical 40°"
    sh.height.setValue(120.0)
    sh.start()
    assert wait(lambda: sh.job is None, 600)
    pump(0.2)
    assert sh.candidates and all(candidate_fail_layers(c) == 0 for c in sh.candidates)

    def files():
        return sorted(str(p) for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".ini")
    before = files()
    pane = next(p for p in sh.panes if getattr(p, "use", None) is not None)
    pane.use.click()
    pump(0.3)
    settle(win)
    assert files() == before and calls == []                          # nothing written, no folder asked
    assert "Optimized design — not saved" in win.windowTitle()
    assert not Path(str(win.model.path)).exists()
    asked = []
    win.dialogs.ask = lambda title, text, choices: (asked.append([k for k, _ in choices]), "cancel")[1]
    plan = win.ps.plan
    win.reset()
    win.open_model(str(OPT_SYN / "SYNTH_mushroom.stl"))
    from PySide6.QtGui import QCloseEvent
    ev = QCloseEvent()
    win.closeEvent(ev)
    assert asked == [["export", "discard", "cancel"]] * 3 and not ev.isAccepted() and win.ps.plan is plan
    win.open_export()
    xs = win._export_sheet
    assert xs.r_stl is not None
    assert wait(lambda: xs.bundle is not None and xs.stl is not None, 300)
    xs.b_all.click()
    pump(0.5)
    names = {p.name for p in win.dialogs.folder_path.iterdir()}
    stem = win.ps.plan.name
    assert {f"{stem}.stl", f"{stem}.lsp", f"{stem}_plan.json", f"{stem}_summary.json"} <= names, names
    assert "not saved" not in win.windowTitle()
    win.dialogs.ask = lambda *a: "discard"


# --------------------------------------------------------------------------- #
# note 2 — the chimney: a cap wider than the tube below (a 90° overhang)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_note2_chimney_cap_supported_and_bore_open(prof_key):
    """Mike: "The optimized design with benchy still fails. Specifically at the chimney, which has a 2D Circle larger
    than the chimney below it being printed, IE a 90 degree overhang." """
    mesh, h, r = synth_chimney()
    prof, orig, cands = run("QA_chimney", mesh, prof_key, "solid", h)
    assert own_slice_fails(orig, prof) >= 1                           # the original's cap jut fails
    assert cands, getattr(cands, "why", "")
    top = orig.sections[-1].area
    for c in cands:
        assert own_slice_fails(c.stack, prof) == 0, c.name
        assert c.stack.sections[-1].area >= 0.98 * top, c.name         # the cap is kept (supported, not cut)
        assert bore_open_share(orig, c.stack, r) >= 0.95, c.name       # the bore stays open on every layer


# --------------------------------------------------------------------------- #
# note 3 — no optimized geometry FAILs; say why when nothing prints; never lose an element silently
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
@pytest.mark.parametrize("case", ["mushroom", "chimney"])
def test_note3_every_candidate_is_0_fail_in_an_independent_reslice(case, prof_key):
    """Mike: "Any optimized geometry should not FAIL." The candidate's own metrics, its result (what the app shows
    after Use this design) and a fresh slice of its sections all read 0 FAIL."""
    from ajslice.io.stl import load_mesh
    if case == "mushroom":
        mesh, h = load_mesh(OPT_SYN / "SYNTH_mushroom.stl"), 0.120
    else:
        mesh, h, _r = synth_chimney()
    prof, _orig, cands = run(f"QA_{case}", mesh, prof_key, "solid", h)
    assert cands
    for c in cands:
        assert int(c.metrics.fail_layers) == 0, c.name
        assert int(H.status_counts(H.layer_status_for(c.result)["statuses"]).get("fail", 0)) == 0, c.name
        assert own_slice_fails(c.stack, prof) == 0, c.name


def test_note3_when_nothing_prints_the_run_says_why_and_what_could_work():
    """PLAN_v1.1 §1: "If nothing reaches 0 FAIL, the app says why in one sentence and names what would work: a size,
    a looser intent, or allowing removal." (Forced here with an operator that cannot help.)"""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import optimize
    cands = optimize(load_mesh(OPT_SYN / "SYNTH_mushroom.stl"), PROFILES["300@40"](), intent="preserve",
                     target_height_mm=0.12, max_width_mm=8.0, name="QA_none", operators=["trim_unsupported"])
    assert len(cands) == 0
    assert cands.why and cands.reasons == [cands.why]
    assert re.search(r"size|intent|removal", cands.why) and cands.suggestions


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_note3_never_closes_a_window_or_door_without_saying_so(prof_key):
    """Mike: "Never delete a design element. Redesign it: thicker, coarser, re-angled, supported." A window may become
    a pointed arch or narrower; a candidate that still closes one must say so in plain words."""
    mesh, h = synth_cabin()
    prof, orig, cands = run("QA_cabin", mesh, prof_key, "preserve", h)
    assert own_slice_fails(orig, prof) >= 1
    assert cands
    probe = see_through(orig, orig)
    assert len(probe["xz"]) == 2 and len(probe["yz"]) == 1          # two windows (side), one door (front)
    silent = []
    for c in cands:
        kept = see_through(orig, c.stack)
        closed = [s for v in kept.values() for s in v if s < 0.25]
        says = any(re.search(r"clos|fill|window|door|opening", w, re.I) for r in c.ops for w in r.warnings)
        if closed and not says:
            silent.append((c.name, kept))
    assert not silent, silent


# --------------------------------------------------------------------------- #
# note 4 — Watch it print
# --------------------------------------------------------------------------- #
@pytest.fixture
def grid_plan():
    from ajslice.generators import pillar_grid
    from ajslice.rules.constraints import run_all_checks
    g = pillar_grid(PROFILES["300@40"](), 220, 0.4, 2, col_angles_deg=[90, 75, 60], name="QAWatch")
    run_all_checks(g)
    return g


def _ws(plan, gl=None, size=(1400, 860)):
    from PySide6.QtWidgets import QApplication
    from ajslice.gui.workspace import Workspace
    ws = Workspace(gl=gl, persist=False)
    ws.resize(*size)
    ws.show()
    st = H.plan_status_for(plan)
    ws.show_plan(plan, st["statuses"], ranges=st["ranges"])
    QApplication.processEvents()
    return ws


def test_note4_watch_it_print_is_labelled_in_every_view_and_saves_mp4_and_gif(qapp, grid_plan, tmp_path):
    """Mike: "Where's the deposition animation functionality? To watch how it prints layer by layer?" """
    import imageio.v2 as iio
    from ajslice.gui import contracts as GC
    from ajslice.gui import video as V
    ws = _ws(grid_plan, gl=False)
    try:
        for m in GC.MODES:
            ws.set_mode(m)
            pump(0.05)
            assert ws.nav.watch_btn.isVisible() and ws.nav.watch_btn.text() == "Watch it print", m
        ws.set_mode("model")
        ws.set_layer(30)
        ws.watch(True)
        assert ws.mode() != "model" and ws.print_mode() and ws.nav.watch_btn.text() == "Stop watching"
        ws.stop_watch()
        ws.set_mode("layer")
        for fmt in ("mp4", "gif"):
            cfg = V.VideoSettings(k0=10, k1=13, width=320, height=240, fps=10, speed=16, fmt=fmt, view="layer",
                                  skip=False)
            r = V.Renderer(ws, cfg, tmp_path / f"qa.{fmt}")
            n = r.begin(V.measure_layers(grid_plan, 10, 13, False))
            while r.step():
                pass
            out = r.finish()
            assert out is not None and out.is_file() and n > 4
            rd = iio.get_reader(str(out))
            got = rd.count_frames() if fmt == "mp4" else len(list(rd))
            rd.close()
            assert got == n, (fmt, got, n)
    finally:
        ws.close()


def test_note4_the_3d_follows_the_2d_layer_at_every_paint_in_split(qapp, grid_plan):
    """Mike's recording: the 3D build-up "doesn't seem to follow" the 2D layer (k 213 vs ≈ 120)."""
    import time as _t
    from PySide6.QtWidgets import QApplication
    from ajslice.gui import view3d as V3
    if not V3.gl_status().ok:
        pytest.skip("needs OpenGL (run under Xvfb)")
    ws = _ws(grid_plan)
    try:
        ws.set_mode("split")
        ws.set_layer(100)
        paints = []
        bv = ws.build_view
        orig = bv.current.paint

        def paint():
            orig()
            paints.append((int(bv.k), int(ws.layer_view.k)))
        bv.current.paint = paint
        ws.set_print_speed(16)
        ws.set_watch_end(160)
        ws.watch(True)
        t0 = _t.monotonic()
        while _t.monotonic() - t0 < 60.0 and ws._pplaying:
            QApplication.processEvents()
            _t.sleep(0.002)
        assert ws.print_state()["k"] == 160 and len(paints) >= 5
        assert max(abs(a - b) for a, b in paints) == 0, paints[:20]
    finally:
        ws.close()


# --------------------------------------------------------------------------- #
# note 5 — layers / height on the pad; each layer's arc rotated (the .lsp itself)
# --------------------------------------------------------------------------- #
def _layer_starts(lsp: str) -> dict:
    """{k: [(n vertices, start angle °), …]} of every LWPOLYLINE of each layer, from the .lsp text."""
    out = {}
    parts = re.split(r"; k=(\d+)\n", lsp)
    for i in range(1, len(parts), 2):
        row = []
        for e in parts[i + 1].split("(entmake (append")[1:]:
            m = re.search(r"\(cons 10 \(list ([-\d.]+) ([-\d.]+)\)\)", e)
            n = re.search(r"\(cons 90 (\d+)\)", e)
            if m and n:
                row.append((int(n.group(1)), math.degrees(math.atan2(float(m.group(2)), float(m.group(1)))) % 360))
        out[int(parts[i])] = row
    return out


def test_note5_pad_x8_is_eight_layers_each_rotated_in_the_lsp(tmp_path):
    """Mike: "I should be able to define the number of layers (or desired height)" and "rotate the arc each layer due
    to the shutter of the nozzle, to prevent accidental peak build ups." """
    import json
    from ajslice.cli import main
    rc = main(["gen", "pad", "--dia", "4", "--layers", "8", "--nozzle", "300", "--droplet", "30", "--layer", "2",
               "--crit", "40", "--out", str(tmp_path), "--summary-json"])
    assert rc == 0
    lsp = (tmp_path / "Pad_2D_4mm_x8.lsp").read_text()
    starts = _layer_starts(lsp)
    assert sorted(starts) == list(range(8))
    spiral = [max(row)[1] for _k, row in sorted(starts.items())]     # the spiral = the longest polyline
    outline = [min(row)[1] for _k, row in sorted(starts.items())]
    for n, (s, o) in enumerate(zip(spiral, outline)):
        assert abs(((s - n * 137.5) + 180) % 360 - 180) < 0.5, (n, s)
        assert abs(((o - s - 180) + 180) % 360 - 180) < 0.5, (n, o, s)
    gaps = [abs(((a - b) + 180) % 360 - 180) for i, a in enumerate(spiral) for b in spiral[i + 1:]]
    assert min(gaps) > 20.0                                           # no two layers share a shutter spot
    summ = json.loads((tmp_path / "Pad_2D_4mm_x8_summary.json").read_text())
    assert summ["layers"] == 8 and summ["layer_status_counts"]["fail"] == 0, summ["layer_status_counts"]
    assert "flags (whole part): FAIL 0" in lsp


def test_note5_pad_card_layers_and_height_make_pad_x8(win):
    win.set_source("param")
    card = win.struct_card
    card.kind.set_current("pad", emit=True)
    pump(0.05)
    card.pad_layers.setValue(8)
    card._layers_edited("pad")
    pump(0.05)
    assert card.params()["name"] == "Pad_2D_4mm_x8"
    h = float(win.settings.state().prof.layer_height_um)
    card.pad_height.setValue(8 * h)
    card._height_edited("pad")
    assert card.layers() == 8 and not card.pad_rot_row.isHidden()
    win.generate()
    settle(win)
    plan = win.ps.plan
    assert plan.name == "Pad_2D_4mm_x8" and plan.n_layers == 8 and int(plan.passes) == 1
    assert int(H.status_counts(win.ps.statuses).get("fail", 0)) == 0


# --------------------------------------------------------------------------- #
# note 6 — a scalloped rim: the app's own diagnosis promises a size, the optimizer keeps that promise
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_note6_scalloped_rim_is_redesigned_where_the_app_says_it_can_be(prof_key):
    """Mike: "the trash bin (500 micron tall, and 640) both resulted in no redesign". At 500 µm the slice's DETAIL
    reason says how many scallops can be kept and at which height; the optimizer then rebuilds fewer, larger scallops
    (F1) either at 500 µm or — when it says why not — at the "Try N µm tall" height the sheet offers."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import diagnose
    from ajslice.pipeline import slice_stl
    cup = OPT_SYN / "SYNTH_scalloped_cup.stl"
    prof = PROFILES[prof_key]()
    res = slice_stl(str(cup), prof, target_height_mm=0.5)
    det = [r for r in diagnose(res).reasons if r.code == "DETAIL"]
    assert det, "the 500 µm slice should report the scallops it cannot print"
    d = det[0].detail
    mesh = load_mesh(cup)
    _p, _o, cands = run("QA_cup", mesh, prof_key, "preserve", 0.5)
    h = 0.5
    if not len(cands):
        hs = sorted(float(x) for x in [d.get("height_for_min_mm")] + list(d.get("heights_mm") or []) if x)
        hs = [x for x in hs if x > 0.5 + 1e-3]
        assert hs and re.search(r"\d+ µm tall", cands.why), cands.why          # "Try N µm tall"
        h = hs[0]
        _p, _o, cands = run("QA_cup", mesh, prof_key, "preserve", h)
    f1 = [c for c in cands if any(o.op == "contour_harmonics" for o in c.ops)]
    assert f1, (h, [c.name for c in cands], getattr(cands, "why", ""))
    for c in f1:
        assert own_slice_fails(c.stack, prof) == 0, c.name


# --------------------------------------------------------------------------- #
# note 7 — a linked pair: exactly two outputs, the jointed one really jointed (slice, STL)
# --------------------------------------------------------------------------- #
def _pair(prof_key):
    # 2026-11-13, design rule (process rule: 'Separate, not articulated'): note 7's two outputs are tested on SYNTH_pin_hinge (the original
    # holds 2 of 2); SYNTH_link_pair's original holds neither part, so it is one design of separate parts (was
    # SYNTH_link_pair)
    from ajslice.io.stl import load_mesh
    return run("QA_pin_hinge", load_mesh(OPT_SYN / "SYNTH_pin_hinge.stl"), prof_key, "preserve", 0.5)


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_note7_two_outputs_and_the_jointed_stl_stays_jointed(prof_key):
    """Mike: "there should be 2 potential outputs, a solid bodied version … and then a version where joints are
    POSSIBLE"; "The chevron optimized mantas prints as a solid manta instead of making the brackets." """
    from ajslice.gui import design as D
    from ajslice.optimize import metrics as M
    from ajslice.optimize.contracts import Candidate
    from ajslice.optimize.stack import stack_from_mesh
    prof, orig, cands = _pair(prof_key)
    assert M.bodies(orig) == 2
    labels = [D.design_label(c) for c in cands]
    # v1.3 (items 1, 3, 2026-11-06): the Jointed title is "Jointed · …" (≤ 6 words): the kind is before " (" or " · "
    assert len(cands) == 2 and {lab.split(" (")[0].split(" · ")[0] for lab in labels} == {"Jointed", "Solid body"}, \
        labels
    # v1.1.1 FIX11: the name counts only links that hold — "Jointed (0 of 1 link move: separate parts, as in the
    # original)" for this pair, whose tongue drops out in the original (was "Jointed (1 of 1 link move)")
    # v1.3 (items 1, 3, 2026-11-06): "Jointed · 1 separate part" (`joints.jointed_title`); was
    # r"Jointed \(\d+ of \d+ links? (?:moves?|locked|hooked)[^()]*\)"
    named = r"Jointed · \d+ [a-z ]+(?:, \d+ [a-z ]+)*"
    assert any(re.fullmatch(named, lab) for lab in labels), labels
    # v1.2 (B2, 2026-11-05): the Solid body is the links bridged, named by the candidate ("Solid body (1 link
    # bridged)"; the low-poly fallback "Solid body (low-poly)") — was "Solid body (links fused)"
    assert any(lab.startswith("Solid body (") for lab in labels), labels
    for c in cands:
        assert own_slice_fails(c.stack, prof) == 0, c.name
    j = next(c for c in cands if D.design_label(c).startswith("Jointed"))
    assert M.bodies(j.stack) == 2 and D.joint_layers(j) and D.joint_layers(j)[0][1] > 0
    mesh, how = D.design_mesh(j)
    back = trimesh.load(io.BytesIO(D.stl_bytes(mesh)), file_type="stl")
    assert len(back.split(only_watertight=False)) == 2                  # each body its own shell
    st2 = stack_from_mesh(back, prof, target_height_mm=D.design_height_mm(j))
    assert M.bodies(st2) == 2                                         # reopened: still two bodies
    jl = D.joint_layers(Candidate(name="re", intent="preserve", ops=j.ops, stack=st2))
    assert jl and jl[0][1] >= 0.9 * D.joint_layers(j)[0][1]           # the gap is still open
    assert own_slice_fails(st2, prof) == 0


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_note7_the_solid_body_stl_is_one_body_and_reopens_to_0_fail(prof_key):
    from ajslice.gui import design as D
    from ajslice.optimize.stack import stack_from_mesh
    prof, _orig, cands = _pair(prof_key)
    s = next(c for c in cands if (D.design_label(c) or "").startswith("Solid body"))   # v1.2 (B2): its own name
    assert own_slice_fails(s.stack, prof) == 0
    mesh, _how = D.design_mesh(s)
    back = trimesh.load(io.BytesIO(D.stl_bytes(mesh)), file_type="stl")
    assert len(back.split(only_watertight=False)) == 1
    st2 = stack_from_mesh(back, prof, target_height_mm=D.design_height_mm(s))
    assert own_slice_fails(st2, prof) == 0


# --------------------------------------------------------------------------- #
# Phase 2 — the lattice page's generator; Calibrate from images on the synthetic images
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_lattice_every_offered_family_prints_struts_at_least_critical(prof_key):
    """Mike: struts "based on critical angle of the given print (IE, if 40 degrees, than 40 degrees or MORE)";
    "Drop log-pile"; "Exempt designed junctions"; cells are the user's "with a warning about the overall print time"."""
    from ajslice import lattice as L
    prof = PROFILES[prof_key]()
    crit = float(prof.critical_angle_deg)
    assert "logpile" not in L.OFFERED_KINDS and set(L.OFFERED_KINDS) == {"pillar_strut", "truss", "cellular"}
    dz = float(prof.layer_height_mm)
    for kind, kw in [("pillar_strut", {"cell": "x"}), ("pillar_strut", {"cell": "pyramid"}),
                     ("truss", {"cell": "bcc"}), ("truss", {"cell": "octet", "cell_shape": "square"}),
                     ("cellular", {"cell_shape": "hex"})]:
        plan = L.lattice(kind, prof, cell_um=400, nx=3, ny=3, **kw)
        flags = L.check_lattice(plan)
        sev = [str(getattr(f.severity, "value", f.severity)).lower() for f in flags]
        assert "fail" not in sev and sev.count("warn") == 0, (kind, kw, [f.code for f in flags if "warn" in str(f.severity).lower()][:5])
        for c in plan.columns:
            cs = sorted(c.centers)
            for (k0, x0, y0), (k1, x1, y1) in zip(cs, cs[1:]):
                step = math.hypot(x1 - x0, y1 - y0)
                if step > 1e-9:
                    assert math.degrees(math.atan2((k1 - k0) * dz, step)) >= crit - 1e-6, (kind, kw, c.id)
        pt = L.print_time_estimate(plan)
        assert (pt["seconds"] > L.LONG_PRINT_WARN_S) == bool(pt.get("warn")), (kind, pt)
    with pytest.raises(ValueError, match=r"nearest valid"):
        L.lattice("pillar_strut", prof, cell_um=400, nx=3, ny=3, strut_angle_deg=crit - 5)


def test_calibrate_from_images_writes_nothing_next_to_the_images(win, tmp_path):
    import hashlib
    from ajslice.gui import demo as DM
    snap = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(IMG_SYN.iterdir())}
    sh = win.open_calib_images()
    sh.set_design("synthetic", fm=DM.synthetic_feature_map(), label_text="SYNTHETIC")
    sh.add_images([IMG_SYN / "SYNTH_lines_1p75um.png"])
    pump(0.2)
    e = sh.entry("SYNTH_lines_1p75um.png")
    tr = DM.synth_truth(e.name)
    bar = sh.ci.find_scale_bar(e.image)
    sh.set_bar_clicks(e, bar[0], bar[1], length_um=tr["bar_um"])
    sh.add_anchor(e, "L1:start", tr["anchors"]["L1:start"])
    sh.add_anchor(e, "L3:end", tr["anchors"]["L3:end"])
    e.confirm()
    sh.measure(e, wait=True)
    widths = sorted(m.value for m in e.result.measurements if m.measure == "width")
    assert all(abs(w - t) <= 2.0 for w, t in zip(widths, tr["widths_um"])), widths
    assert sh.write_to(IMG_SYN) is None and sh.write_to(IMG_SYN / "processed") is None
    res = sh.write_to(tmp_path / "sheet")
    assert res is not None and (tmp_path / "sheet" / "measurements.csv").is_file()
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(IMG_SYN.iterdir())} == snap
    assert not (IMG_SYN / "processed").exists()
