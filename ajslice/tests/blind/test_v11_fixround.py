"""
Blind QA v1.1 (QA2, 2026-11-03) — the fix round (master after the F1 / F2 merges), checked the way Mike uses the app,
on SYNTHETIC designs only (built here in code, or the committed fixtures/optimizer/synthetic files). Nothing here reads
or refers to a third-party model.

What the fix round claims (docs/CHANGELOG.md §1.1.0, docs/OPTIMIZE.md §3c / §5) and Mike's rules (PLAN_v1.1 §1 / §4):
"Never delete a design element. Redesign it: thicker, coarser, re-angled, supported." Every optimized design prints
(0 FAIL). Articulated models get exactly two outputs. A clean exported STL: only the real bodies, each closed.

Profiles: Mike's header profile (preset 300: droplet 30 µm, layer 2 µm, critical 40°) and 300-LFP (55° [ASSUMED]).

The design elements are measured HERE, not with the app's own judge: the print of a layer is rebuilt from the plan the
.lsp gets (every path a bead of the line width along its centreline, every pillar drop a disc of stroke / 2 + ArcR − droplet / 2 —
the footprint model OPTIMIZE.md §3c documents).

A test that shows a real defect is xfail with the reason (so the suite stays green and the defect stays visible).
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

import shapely  # noqa: E402
import trimesh  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402

from ajslice.ui import _helpers as H  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OPT_SYN = REPO / "fixtures" / "optimizer" / "synthetic"
PROFILES = {"300@40": lambda: H.build_profile(300, {}), "300-LFP@55": lambda: H.build_profile("300-LFP", {})}
_RUNS: dict = {}


# --------------------------------------------------------------------------- #
# SYNTHETIC designs (built here; never a print, never a third-party model)
# --------------------------------------------------------------------------- #
def _m3(man):
    mm = man.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))


def synth_two_bodies(profile):
    """A two-body design as the optimizer hands it over: a tapered round body (fine outline, every layer different,
    so its shell has ~20,000 faces) and a plain block 120 µm away (12 faces). 40 layers."""
    from ajslice.optimize.contracts import SectionStack
    dz = float(profile.layer_height_mm)
    n = 40
    secs = [Point(0, 0).buffer(0.2 - 0.001 * k, quad_segs=32).union(box(0.32, -0.1, 0.52, 0.1)) for k in range(n)]
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz, name="QA2_two")


def synth_chimney():
    """Benchy's chimney at 500 µm, rebuilt as a synthetic part: a base 200 × 200 × 40 µm, a compact tube Ø66 µm with a
    Ø31 µm bore, 120 µm tall (z 40–160 µm, layers 20–79), and a cap Ø80 µm × 4 µm over it (bore through it). The
    slicer prints a column that compact as ONE drop per layer, so the original's print has no bore at all.
    Returns (mesh mm, height mm, (first, last) bore layer of the tube)."""
    import manifold3d as m3
    base = m3.Manifold.cube([0.2, 0.2, 0.04], center=True).translate([0, 0, 0.02])
    tube = m3.Manifold.cylinder(0.12, 0.033, 0.033, 96).translate([0, 0, 0.04])
    cap = m3.Manifold.cylinder(0.004, 0.040, 0.040, 96).translate([0, 0, 0.16])
    bore = m3.Manifold.cylinder(0.13, 0.0155, 0.0155, 96).translate([0, 0, 0.04])
    return _m3((base + tube + cap) - bore), 0.164, (21, 79)


def synth_cabin():
    """QA1's cabin: a hollow box 600 × 400 × 340 µm (walls 60 µm, floor 40 µm) under a flat 40 µm roof, two windows
    straight through both long walls (seen from the front, XZ) and a door through both short walls (seen from the
    side, YZ)."""
    import manifold3d as m3

    def bx(sx, sy, sz, cx, cy, cz):
        return m3.Manifold.cube([sx, sy, sz], center=True).translate([cx, cy, cz])
    shell = bx(0.6, 0.4, 0.34, 0, 0, 0.17) - bx(0.48, 0.28, 0.30, 0, 0, 0.15) + bx(0.6, 0.4, 0.04, 0, 0, 0.02)
    for hole in (bx(0.12, 0.6, 0.10, -0.15, 0, 0.18), bx(0.12, 0.6, 0.10, 0.15, 0, 0.18), bx(0.8, 0.10, 0.18, 0, 0, 0.13)):
        shell = shell - hole
    return _m3(shell), 0.340


def run(key: str, mesh, prof_key: str, intent: str, height_mm: float, **kw):
    """optimize() as the app's sheet calls it (the header profile, max width 8 mm), once per module."""
    from ajslice.optimize.candidates import _source_stack
    from ajslice.tests.test_v17_t3 import app_run, shared_name
    k = (key, prof_key, intent, round(height_mm, 6), tuple(sorted((a, str(b)) for a, b in kw.items())))
    if k not in _RUNS:
        prof = PROFILES[prof_key]()
    # 2026-11-14, T-d (process rule, design rule: a shared cached run; this file keeps its own mesh developer and
    # its own assertions): the run goes through the test cache (`test_v17_t3.app_run`); the cabin and the pin hinge
    # carry one shared label so that the files that optimize them with the same mesh, profile and options share
    # one stored result (was `optimize(…, name=key, …)` here, once per module)
        cands = app_run(mesh, prof, intent=intent, height_mm=height_mm, name=shared_name(key), **kw)
        orig = _source_stack(mesh, prof, height_mm, 8.0, key)[0]
        _RUNS[k] = (prof, orig, cands)
    return _RUNS[k]


# --------------------------------------------------------------------------- #
# what the .lsp prints (rebuilt here from the plan)
# --------------------------------------------------------------------------- #
def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def printed_views(plan, profile) -> list:
    from ajslice.model import printed_arc_radius_mm
    from ajslice.slicer.support import path_coords
    half = float(profile.line_width_mm) / 2.0
    d = float(profile.droplet_mm)
    per: dict = {}
    for f in plan.paths:
        c = path_coords(f)
        if not c:
            continue
        g = Point(c[0]) if len({(round(x, 9), round(y, 9)) for x, y in c}) == 1 else LineString(c)
        per.setdefault(int(f.k), []).append(g.buffer(half, quad_segs=4))
    for col in plan.columns:
        # v1.6 work-package M1 (process rule: an R15 pillar prints 55 µm): a drop prints stroke / 2 + ArcR − droplet / 2
        # (`model.printed_arc_radius_mm`), was ArcR + droplet / 2
        for (k, x, y) in col.centers:                  # v1.6 work-package: the drop the column prints on layer k
            r = printed_arc_radius_mm(float(col.radius_at(k)), d, float(profile.arc_stroke_mm))
            per.setdefault(int(k), []).append(Point(x, y).buffer(r, quad_segs=8))
    return [shapely.union_all(per[k]) if k in per else Polygon() for k in range(len(plan.layers))]


def fail_layers(res) -> int:
    return int(H.status_counts(H.layer_status_for(res)["statuses"]).get("fail", 0))


# --------------------------------------------------------------------------- #
# Export: the design STL and what the Export sheet says about it
# --------------------------------------------------------------------------- #
def test_export_note_names_every_body_of_the_stl():
    """CHANGELOG 1.1.0: "A clean exported STL. Only the real bodies, each closed and facing outward." The Export sheet's
    line under *Design STL* must count the bodies the file holds."""
    from ajslice.gui import design as D
    from ajslice.gui.export import design_stl
    from ajslice.optimize.contracts import Candidate
    from ajslice.optimize.stack import stack_to_mesh
    from ajslice.pipeline import slice_sections
    prof = PROFILES["300@40"]()
    st = synth_two_bodies(prof)
    res = slice_sections(st, prof, name="QA2_two")
    c = Candidate(name="Jointed (1 of 1 link move)", intent="preserve", ops=[], stack=st, result=res,
                  mesh=stack_to_mesh(st, per_body=True, profile=prof))
    data, note = design_stl(c)
    back = trimesh.load(io.BytesIO(data), file_type="stl")
    shells = back.split(only_watertight=False)
    assert len(shells) == 2 and all(s.is_watertight for s in shells)          # the file is right: 2 closed bodies
    assert all(abs(float(s.volume)) > 1e-4 for s in shells)                  # both real (≥ 0.0001 mm³), not slivers
    assert note.startswith("2 bodies"), note
    assert D.n_shells(back) == 2


def _bore_open_layers(views, k0: int, k1: int, at=(0.0, 0.0)) -> int:
    """Layers k0..k1 whose view has a hole around `at` (the bore's axis)."""
    p = Point(*at)
    n = 0
    for k in range(k0, k1 + 1):
        g = views[k] if k < len(views) else Polygon()
        n += any(Polygon(r).contains(p) for q in _polys(g) for r in q.interiors)
    return n


def _silhouette(views, axis: int, frame: dict, nz: int) -> np.ndarray:
    """Front (axis 0, XZ) or side (axis 1, YZ) silhouette: per layer the union of each connected part's extent."""
    lo, hi = (frame["x0"], frame["x1"]) if axis == 0 else (frame["y0"], frame["y1"])
    n = int(math.ceil((hi - lo) / frame["p"]))
    img = np.zeros((nz, n), bool)
    for k, g in enumerate(views[:nz]):
        for q in _polys(g):
            a, b = (q.bounds[0], q.bounds[2]) if axis == 0 else (q.bounds[1], q.bounds[3])
            img[k, max(0, int((a - lo) / frame["p"])):min(n, int(math.ceil((b - lo) / frame["p"])))] = True
    return img


def _openings(img: np.ndarray, min_px: int = 6) -> list:
    """See-through openings of a silhouette: background regions that do not touch the border."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(~img)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    return [lab == i for i in range(1, n + 1) if i not in border and (lab == i).sum() >= min_px]


# --------------------------------------------------------------------------- #
# Benchy's chimney: the bore printed open (CHANGELOG 1.1.0 "Benchy's chimney"), named for what changed
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_chimney_bore_is_open_in_the_print_of_every_candidate(prof_key):
    """CHANGELOG 1.1.0: "A bore the slicer would print as one drop per layer is widened to the smallest printable
    opening with a wall round it, so the cap is supported and the bore stays open." — in the PRINT (the .lsp's paths),
    not only in the design."""
    from ajslice.pipeline import slice_sections
    mesh, h, (k0, k1) = synth_chimney()
    prof, orig, cands = run("QA2_chimney", mesh, prof_key, "solid", h)
    o_print = printed_views(slice_sections(orig, prof).plan, prof)
    assert _bore_open_layers(o_print, k0, k1) == 0                     # the original prints the bore closed
    assert _bore_open_layers(orig.sections, k0, k1) == k1 - k0 + 1      # (its design has it on every layer)
    assert cands, getattr(cands, "why", "")
    for c in cands:
        assert fail_layers(c.result) == 0, c.name
        n = _bore_open_layers(printed_views(c.result.plan, prof), k0, k1)
        assert n == k1 - k0 + 1, (c.name, n)
        assert c.stack.sections[-1].area >= 0.98 * orig.sections[-1].area, c.name     # the cap is kept


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_a_changed_design_is_never_named_no_change(prof_key):
    """OPTIMIZE.md §3: "Each candidate is named after what changed." A redesigned bore is a change Mike will look
    for: the pane must not say "No change" when the design differs from the original."""
    mesh, h, (k0, k1) = synth_chimney()
    prof, orig, cands = run("QA2_chimney", mesh, prof_key, "solid", h)
    assert cands
    for c in cands:
        changed = any(not c.stack.sections[k].equals(orig.sections[k]) for k in range(orig.n_layers))
        assert changed and {r.op for r in c.ops} & {"widen_bores", "widen_below"}
        assert c.name.lower() != "no change", [r.op for r in c.ops]


# --------------------------------------------------------------------------- #
# windows and a door: kept open in the print, the filled hollow said in a plain line
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_cabin_windows_and_door_stay_open_in_the_print(prof_key):
    """Mike: "Never delete a design element. Redesign it: thicker, coarser, re-angled, supported." CHANGELOG 1.1.0:
    "Doors, windows, see-through openings … stay open in the app's own slice of every candidate: narrower or pointed is
    fine, filled is not … a hollow under a flat roof, is said in a plain line"."""
    from ajslice.optimize.stack import layer_geometry
    from ajslice.pipeline import slice_sections
    mesh, h = synth_cabin()
    prof, orig, cands = run("QA2_cabin", mesh, prof_key, "preserve", h)
    assert cands, getattr(cands, "why", "")
    od = [layer_geometry(orig, k) for k in range(orig.n_layers)]
    op = printed_views(slice_sections(orig, prof).plan, prof)
    allb = [g.bounds for g in od if not g.is_empty]
    fr = {"x0": min(b[0] for b in allb) - 0.02, "x1": max(b[2] for b in allb) + 0.02,
          "y0": min(b[1] for b in allb) - 0.02, "y1": max(b[3] for b in allb) + 0.02, "p": 0.004}
    nz = orig.n_layers
    refs = {ax: _openings(_silhouette(od, ax, fr, nz)) for ax in (0, 1)}
    assert len(refs[0]) == 2 and len(refs[1]) == 1                   # two windows (front), one door (side)
    o_imgs = {ax: _silhouette(op, ax, fr, nz) for ax in (0, 1)}
    for ax in (0, 1):
        for m in refs[ax]:
            assert float((m & ~o_imgs[ax]).sum()) / m.sum() >= 0.5     # the original's print keeps each one open
    for c in cands:
        assert fail_layers(c.result) == 0, c.name
        cp = printed_views(c.result.plan, prof)
        for ax in (0, 1):
            ci = _silhouette(cp, ax, fr, nz)
            for m in refs[ax]:
                share = float((m & ~ci).sum()) / m.sum()
                assert share >= 0.25, (c.name, "front" if ax == 0 else "side", round(share, 3))
        lines = [w for r in c.ops for w in r.warnings]
        # 2026-12-04 (1.8 E6, design rule; found by the wave 3 gate's full test run): the cabin's room is no longer filled —
        # the design keeps it open on a column and says so ("this candidate keeps the room under a roof … open: the
        # ceiling stands … (its ceiling is a bridge); open up to layer 144, its top (layers 145–149) closed in print,
        # 83 % open in print (100 % before)" at 300; 74 % at 300-LFP, ours).  Either sentence says what became of it.
        assert any(re.search(r"hollow.*flat ceiling|keeps the room under a roof.*its ceiling is a bridge", w)
                   for w in lines), lines                                 # what became of the cabin inside is said


# --------------------------------------------------------------------------- #
# no candidate: the suggestion never sends maintainer back and forth between the intents
# --------------------------------------------------------------------------- #
def test_the_second_intent_never_names_the_first_back():
    """CHANGELOG 1.1.0: "It never sends you back and forth between the two intents." The app runs each intent in its
    own process and passes the first run's `outcome` (OPTIMIZE.md §3b). Forced empty with an operator that cannot
    help."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import optimize
    mesh = load_mesh(OPT_SYN / "SYNTH_mushroom.stl")
    prof = PROFILES["300@40"]()
    kw = dict(target_height_mm=0.12, max_width_mm=8.0, name="QA2_circ", operators=["trim_unsupported"])
    a = optimize(mesh, prof, intent="preserve", **kw)
    b = optimize(mesh, prof, intent="solid", other_outcome=dict(a.outcome), **kw)
    assert len(a) == 0 and len(b) == 0 and a.why and b.why
    assert not any("intent" in s.lower() for s in b.suggestions), b.suggestions
    assert "preserve design intent gave no candidate" in b.why.lower(), b.why


# --------------------------------------------------------------------------- #
# the articulated pair: a half stopped by its time budget says why and offers to run without the limit
# --------------------------------------------------------------------------- #
def _pair(prof_key="300@40", **kw):
    # 2026-11-13, design rule (process rule: 'Separate, not articulated'): the articulated pair is SYNTH_pin_hinge's (the original holds
    # 2 of 2); SYNTH_link_pair's original holds neither part, so it is one design of separate parts (was SYNTH_link_pair)
    from ajslice.io.stl import load_mesh
    return run("QA2_pin_hinge", load_mesh(OPT_SYN / "SYNTH_pin_hinge.stl"), prof_key, "preserve", 0.5, **kw)


pytest.importorskip("PySide6")
from ajslice.tests.test_gui_app import load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401


def _fake_optimize(cands):
    """A stand-in for candidates.optimize with its keywords (so the sheet still sees `chain_budget_s`), returning
    `cands`."""
    def optimize(source, profile, *, intent, target_height_mm=0.5, max_width_mm=8.0, allow_removal=False,
                 progress=None, cancel=None, max_candidates=3, name=None, operators=None, chain_budget_s="auto",
                 other_outcome=None):
        return cands
    return optimize


def _sheet_with(win, cands, intent="preserve", height_um=500.0):
    """The real Optimize for AJ… sheet on the synthetic link pair, fed `cands` as the optimizer's result (the worker is
    bypassed: optimize is replaced in this process, so the sheet runs it in-process). Returns (sheet, starts)."""
    from ajslice.optimize import candidates as CM
    from ajslice.optimize import worker as Wk
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    win.settings.set_values({"critical_angle_deg": 40.0, "droplet_um": 30.0, "layer_height_um": 2.0})
    load(win, OPT_SYN / "SYNTH_pin_hinge.stl")                        # (design rule, 2026-11-13: was SYNTH_link_pair)
    win.model_card.height.setValue(height_um)
    win.model_card._typed("height")
    settle(win)
    slice_and_wait(win)
    win.open_optimizer()
    sh = win._opt_sheet
    sh.intent.set_current(intent, emit=True)
    sh.height.setValue(height_um)
    real = CM.optimize
    CM.optimize = _fake_optimize(cands)
    try:
        sh.start()
        assert wait(lambda: sh.job is None, 300)
        pump(0.3)
    finally:
        CM.optimize = real
    starts = []
    real_start = Wk.start
    Wk.start = lambda source, prof, prm, stem, **kw: (starts.append(dict(prm)), real_start(source, prof, prm, stem,
                                                                                            **kw))[1]
    return sh, starts, (Wk, real_start)


def test_a_half_stopped_for_time_says_why_and_offers_the_unlimited_run(win):
    """CHANGELOG 1.1.0: "Each gets its own time budget …; when one still stops, its pane says why and offers *Run it
    without the time limit*." The Solid body half is removed from a real run's result and recorded as stopped for
    time, as `optimize` records it (`result.skipped`)."""
    from ajslice.gui import design as D
    from ajslice.optimize import candidates as CM
    from ajslice.optimize import worker as Wk
    _prof, _orig, cands = _pair()
    j = next(c for c in cands if (D.design_label(c) or "").startswith("Jointed"))
    held = CM.Candidates([j], diagnosis=cands.diagnosis, original=cands.original, notes=list(cands.notes),
                         skipped=[{"output": "solid_body", "chain": "Low-poly body", "reason": "time", "seconds": 600.4,
                                   "budget_s": 600.0, "text": "Low-poly body: stopped — over its time budget (600 s of "
                                                              "CPU)"}])
    sh, starts, (Wk_, real_start) = _sheet_with(win, held)
    try:
        assert [p.title.text().split(" · ", 1)[-1] for p in sh.panes[1:]] == [D.design_label(j)]
        mp = [m for m in sh.missing_panes if m.kind == "solid"]
        assert len(mp) == 1 and "time budget" in mp[0].why, [m.why for m in sh.missing_panes]
        assert mp[0].unlimited is not None and mp[0].unlimited.isVisibleTo(mp[0])
        assert sh.summary.text().startswith("1 candidate") and "solid body is missing" in sh.summary.text()
        CM_real = CM.optimize
        CM.optimize = _fake_optimize(held)
        try:
            mp[0].unlimited.click()
            pump(0.2)
            assert starts and "chain_budget_s" in starts[-1] and starts[-1]["chain_budget_s"] is None, starts
            assert wait(lambda: sh.job is None, 300)
        finally:
            CM.optimize = CM_real
    finally:
        Wk_.start = real_start


def test_when_every_half_stops_for_time_the_sheet_still_offers_the_unlimited_run(win):
    from PySide6.QtWidgets import QPushButton
    _prof, _orig, cands = _pair(chain_budget_s=0.5)
    assert len(cands) == 0 and {s["reason"] for s in cands.skipped} == {"time"}, cands.skipped
    assert {s["output"] for s in cands.skipped} >= {"jointed", "solid_body"}
    sh, _starts, (Wk_, real_start) = _sheet_with(win, cands)
    try:
        assert "larger size" not in cands.why, cands.why
        btn = [b for b in sh.findChildren(QPushButton) if "without the time limit" in b.text() and b.isVisibleTo(sh)]
        assert btn, sh.empty.isVisible()
    finally:
        Wk_.start = real_start


# --------------------------------------------------------------------------- #
# the no-candidate page: the reason is readable (no clipped lines)
# --------------------------------------------------------------------------- #
LONG_WHY = ("No redesign prints without failing layers at this size: 3 design(s) were made, but each still failed "
            "after repair (it still fails on 2 layer(s) after 4 repair rounds (ANGLE at layer 120–121); the support "
            "there would have to close the gap to another body or an opening, which a repair never does). What could "
            "work: a larger size (about 590 µm tall), the Solid / max infill intent or allowing removal of material "
            "(the \"Allow removing material\" box).")


def test_the_no_candidate_reason_is_drawn_in_full(win):
    """CHANGELOG 1.1.0: "When nothing reaches 0 FAIL the app says why in one sentence and names what would work, with a
    number" — it has to be readable: every line of the banner gets the height its wrapped text needs."""
    from PySide6.QtWidgets import QLabel
    from ajslice.optimize import candidates as CM
    empty = CM.Candidates([], why=LONG_WHY, suggestions=["a larger size (about 590 µm tall)"])
    sh, _starts, (Wk_, real_start) = _sheet_with(win, empty)
    try:
        assert sh.empty.isVisible()
        pump(0.3)
        labs = [w for w in sh.empty.findChildren(QLabel) if w.isVisibleTo(sh.empty) and w.text().strip()]
        assert any("590 µm tall" in w.text() for w in labs), [w.text() for w in labs]
        short = [(w.text()[:60], w.height(), w.heightForWidth(w.width())) for w in labs
                 if w.wordWrap() and w.heightForWidth(w.width()) > w.height() + 1]
        assert not short, short
    finally:
        Wk_.start = real_start


# --------------------------------------------------------------------------- #
# the version the app reports (What's new, About, the design STL's header)
# --------------------------------------------------------------------------- #
def test_whats_new_shows_the_section_of_this_release():
    """CHANGELOG: "*What's new* in the app shows the section of the running version (Help menu; it also opens once
    after an update)." The newest section is 1.1.0.  (QA2 finding — the package still reported 1.0.0 — fixed by the
    1.1.0 version bump; the xfail is removed.)"""
    from ajslice import appinfo as AI
    newest = next(v for v, _h, _b in AI.changelog_sections() if v)
    assert AI.version() == newest, (AI.version(), newest)
    head, _body, exact = AI.changelog_section()
    assert exact and head.startswith(newest), head


# --------------------------------------------------------------------------- #
# the exported STL of every synthetic candidate: clean, and it reopens as the design (0 FAIL)
# --------------------------------------------------------------------------- #
def _exports():
    from ajslice.io.stl import load_mesh
    out = []
    for prof_key in PROFILES:
        mesh, h, _ks = synth_chimney()
        out.append(("QA2_chimney", mesh, prof_key, "solid", h))
        mesh, h = synth_cabin()
        out.append(("QA2_cabin", mesh, prof_key, "preserve", h))
    out.append(("QA2_link_pair", load_mesh(OPT_SYN / "SYNTH_link_pair.stl"), "300@40", "preserve", 0.5))
    return out


@pytest.mark.parametrize("i", range(5))
def test_every_exported_design_stl_is_clean_and_reopens_without_a_fail(i, tmp_path):
    """CHANGELOG 1.1.0: "A clean exported STL. Only the real bodies, each closed and facing outward … Before writing,
    Export checks that the file reopens without a FAIL the design does not have." Reopened here as Mike does: the STL
    file sliced at its own height (pipeline.slice_stl, the app's Slice)."""
    from ajslice.gui.export import design_stl
    from ajslice.optimize.stack import mesh_report, read_design_header
    from ajslice.pipeline import slice_stl
    key, mesh, prof_key, intent, h = _exports()[i]
    prof, _orig, cands = run(key, mesh, prof_key, intent, h)
    assert cands
    for j, c in enumerate(cands):
        data, _note = design_stl(c)
        assert read_design_header(data) is not None
        p = tmp_path / f"{key}_{j}.stl"
        p.write_bytes(data)
        back = trimesh.load(str(p), file_type="stl")
        rep = mesh_report(back)
        # (an inward shell is a closed void inside a body — a hollow support's cavity — and is fine)
        assert rep["zero_volume_shells"] == 0 and rep["open_shells"] == 0, (c.name, rep)
        res = slice_stl(str(p), prof, target_height_mm=float(back.extents[2]))
        assert fail_layers(res) == 0, (c.name, [f.message[:120] for f in res.plan.flags
                                                if str(getattr(f.severity, "value", f.severity)) == "fail"][:3])


# --------------------------------------------------------------------------- #
# Export → reopen the STL in the app → Slice: the design at its own size, 0 FAIL, the joint gap open
# --------------------------------------------------------------------------- #
def test_a_reopened_design_stl_opens_at_its_own_size_and_slices_without_a_fail(win, tmp_path):
    """Mike's flow after Export: open the exported STL, press Slice. CHANGELOG 1.1.0: "The header marks it as an ajslice
    design, so a reopened file is not offered for optimizing again and does not shift." The design was made, checked
    and exported at its own size; reopened it must be sliced at that size (×1), or its gaps and lines change."""
    from ajslice.gui import design as D
    from ajslice.gui.export import design_stl
    _prof, _orig, cands = _pair()
    j = next(c for c in cands if (D.design_label(c) or "").startswith("Jointed"))
    data, _note = design_stl(j)
    p = tmp_path / "QA2_pair_jointed.stl"
    p.write_bytes(data)
    h_um = float(trimesh.load(str(p), file_type="stl").extents[2]) * 1000.0
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    win.settings.set_values({"critical_angle_deg": 40.0, "droplet_um": 30.0, "layer_height_um": 2.0})
    load(win, p)
    assert getattr(win.model, "design", None)                               # known as an ajslice design
    slice_and_wait(win)
    assert not win.inspector.verdict.b_opt.isVisible()                      # no "Optimize for AJ…" offer
    n = int(win.ps.plan.n_layers)
    assert abs(n * 2.0 - h_um) <= 2.0, (n, h_um, win.model_card.height.value(), win.model_card.scale.value())
    assert int(H.status_counts(win.ps.statuses).get("fail", 0)) == 0


def test_the_jointed_output_never_says_fused_or_lfp_on_preset_300():
    """OPTIMIZE.md §3: "the fused / fracture wording is the Solid body's only, and "LFP" is said only on an LFP profile
    (v1.1 F1)"."""
    from ajslice.gui import design as D
    _prof, _orig, cands = _pair()
    j = next(c for c in cands if (D.design_label(c) or "").startswith("Jointed"))
    said = [r.summary for r in j.ops] + [w for r in j.ops for w in r.warnings]
    assert not any(re.search(r"rigid-fused|\bLFP\b|fracture", s) for s in said), said


@pytest.mark.parametrize("intent", ["solid", "preserve"])
def test_the_articulated_pair_is_listed_as_the_intent_says(intent):
    """OPTIMIZE.md §3: "solid lists the solid body first, preserve the jointed one"."""
    from ajslice.gui import design as D
    from ajslice.io.stl import load_mesh
    # 2026-11-13, design rule (process rule: 'Separate, not articulated'): on SYNTH_pin_hinge (was SYNTH_link_pair, now separate parts)
    _prof, _orig, cands = run("QA2_pin_hinge", load_mesh(OPT_SYN / "SYNTH_pin_hinge.stl"), "300@40", intent, 0.5)
    labels = [D.design_label(c) or c.name for c in cands]
    assert len(labels) == 2, labels
    assert labels[0].startswith("Solid body" if intent == "solid" else "Jointed"), labels
