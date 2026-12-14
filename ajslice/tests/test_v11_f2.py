"""
v1.1 fix round,: a clean exported STL and the GUI items of
the blind QA (2026-11-02).

* The STL — a design exports its real bodies only: no zero-volume / degenerate shells, closed, outward, welded on the
  float32 grid of a binary STL (reading it back is the identity), the header "ajslice <version> optimized design
  <name>"; reopened at the same size and profile it slices like the design (0 FAIL, the design's own WARN count), with
  no shift and every section within a tenth of a trace; the jointed pair keeps its gap.
* No "Optimize for AJ…" offer on an optimized design (this session's, or a reopened ajslice export); it still appears
  on a failing plain STL.  Tiny slivers are told honestly ("N tiny slivers, X µm² in total, are below one droplet and
  are skipped"), never as "parts left out", and make no offer.
* The missing half of an articulated pair shows `skipped` text; *Run it without the time limit* appears
  for the "time" reason only (and only when optimize() takes `chain_budget_s`) and passes `chain_budget_s=None`
  through `optimize.worker`; the header counts what is shown and names the missing half.
* One design name in the Export / Discard / Cancel question; the inspector's layer panel follows Watch it print; the
  no-candidate panel says each sentence once; no CLI flag in app text.

SYNTHETIC inputs only: stacks built here, the committed synthetic fixtures, the contract stub optimizer, and the blind
QA's cached optimizer runs of SYNTH_link_pair (`blind.test_v11_notes._pair`, shared when both files run together).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import io
import math
import re
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import shapely  # noqa: E402
import trimesh  # noqa: E402
from shapely.geometry import MultiPolygon, Point, Polygon, box  # noqa: E402

from ajslice.optimize import stack as S  # noqa: E402
from ajslice.optimize.contracts import Candidate, OpReport, Reason, SectionStack  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MUSHROOM = REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"
PROFILES = {"300@40": lambda: H.build_profile(300, {}), "300-LFP@55": lambda: H.build_profile("300-LFP", {})}


def reload(data: bytes):
    return trimesh.load(io.BytesIO(data), file_type="stl")


def counts_of(stack, prof) -> dict:
    from ajslice.pipeline import slice_sections
    return H.status_counts(H.layer_status_for(slice_sections(stack, prof))["statuses"])


def thicker_than(a, b, width_mm: float) -> bool:
    """Some part of the difference between two sections holds a disc `width_mm` across."""
    d = shapely.symmetric_difference(a, b)
    return not d.is_empty and not d.buffer(-width_mm / 2.0, quad_segs=4).is_empty


def centre(stack) -> tuple:
    b = S.bounds_xy(stack)
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


# --------------------------------------------------------------------------- #
# the STL: a synthetic stack with section noise (fast, exact)
# --------------------------------------------------------------------------- #
def noisy_stack(prof, n: int = 30, dx: float = 0.0123, dy: float = -0.0071) -> SectionStack:
    """A 400 × 300 µm block with a real Ø100 µm bore, off-centre by (12.3, −7.1) µm, plus the noise QA found in the
    fused links: a ≈ 7 nm² hole (a void shell in the old STL) and a 0.49 µm² island (a zero-volume shell)."""
    h = float(prof.layer_height_mm)
    bore = Point(dx, dy).buffer(0.05, 32)
    tiny = Polygon([(0.12 + dx, 0.08 + dy), (0.12 + dx + 1e-5, 0.08 + dy), (0.12 + dx, 0.08 + dy + 1.4e-6)])
    body = Polygon(box(-0.2 + dx, -0.15 + dy, 0.2 + dx, 0.15 + dy).exterior, [bore.exterior.coords, tiny.exterior.coords])
    island = box(0.3 + dx, 0.3 + dy, 0.3 + dx + 7e-4, 0.3 + dy + 7e-4)
    sec = MultiPolygon([body, island])
    assert sec.is_valid
    return SectionStack(sections=[sec] * n, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h,
                        name="SYNTH_noisy", meta={"arc_diameter_um": prof.arc_diameter_um, "line_width_um": prof.line_width_um})


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_section_noise_is_left_out_the_bore_kept_and_the_stl_reads_back_unchanged(prof_key):
    prof = PROFILES[prof_key]()
    st = noisy_stack(prof)
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    rep = m.metadata["mesh_report"]
    assert rep["islands"] == 1 and rep["holes"] == 1                    # one run: the noise once, the bore kept
    assert m.metadata["ajslice_mesh"] == S.MESH_FORMAT
    data = S.stl_bytes(m)
    assert data[:80].rstrip(b"\0").decode() == S.design_header("SYNTH_noisy")
    back = reload(data)
    r = S.mesh_report(back)
    assert (r["shells"], r["zero_volume_shells"], r["open_shells"], r["inward_shells"]) == (1, 0, 0, 0), r
    assert back.is_watertight and back.is_winding_consistent and back.volume > 0          # closed, outward
    assert len(back.faces) == len(m.faces) and len(back.vertices) == len(m.vertices)      # welded: the identity
    assert S.read_design_header(back) == {"version": S.design_header("x").split()[1], "name": "SYNTH_noisy",
                                          "text": S.design_header("SYNTH_noisy")}
    st2 = S.stack_from_mesh(back, prof, target_height_mm=st.n_layers * st.layer_height_mm)
    assert st2.n_layers == st.n_layers
    assert np.allclose(centre(st2), (0.0123, -0.0071), atol=1e-6)        # the block where it was: no re-centring
    k = st.n_layers // 2
    assert sum(len(p.interiors) for p in S.section_parts(st2.sections[k])) == 1      # the bore is still there
    assert not thicker_than(S.layer_geometry(st, k), S.layer_geometry(st2, k), prof.line_width_mm / 10.0)
    assert counts_of(st2, prof) == counts_of(st, prof)


def test_a_plain_mesh_is_still_centred_and_the_header_is_read_from_bytes_and_metadata():
    prof = PROFILES["300@40"]()
    st = noisy_stack(prof)
    m = S.stack_to_mesh(st, profile=prof)
    plain = reload(S.stl_bytes(m, header=""))                            # no header: an STL like any other
    assert S.read_design_header(plain) is None
    st2 = S.stack_from_mesh(plain, prof, target_height_mm=0.06)
    assert np.allclose(centre(st2), (0.0, 0.0), atol=1e-6)               # the pipeline's centring, as before
    assert S.read_design_header(S.stl_bytes(m))["name"] == "SYNTH_noisy"
    assert S.read_design_header(b"solid ascii stl\n") is None and S.read_design_header(m)["name"] == "SYNTH_noisy"
    assert not S.design_header("x" * 200).startswith("solid") and len(S.design_header("x" * 200)) == 80


def test_the_whole_design_shares_one_coordinate_budget(monkeypatch):
    """Per-body meshing gave every body the full budget (the manta's 6 bodies: 1.34 M faces at 10 nm)."""
    prof = PROFILES["300@40"]()
    h = float(prof.layer_height_mm)
    discs = [Point(x, 0).buffer(0.08, 256) for x in (-0.6, -0.2, 0.2, 0.6)]
    st = SectionStack(sections=[MultiPolygon(discs)] * 4, z_mm=[(k + 0.5) * h for k in range(4)], layer_height_mm=h,
                      name="SYNTH_four")
    one = int(shapely.get_num_coordinates(shapely.simplify(shapely.normalize(discs[0]), S.MESH_TOL_MM,
                                                            preserve_topology=True)))
    monkeypatch.setattr(S, "MESH_MAX_COORDS", 2 * one)                  # each body fits alone, the four do not
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    assert m.metadata["bodies"] == 4
    assert m.metadata["mesh_report"]["section_tol_mm"] > S.MESH_TOL_MM


def test_verified_mesh_steps_down_until_the_reopen_adds_no_fail(monkeypatch):
    """A coarse mesh (the memory budget) is exported only when it reopens without a FAIL the design does not
    have; else the next finer tolerance, down to the exact 10 nm (the manta at 300, ours: the jointed design FAILs
    9 layers at 1 µm and 0 at 0.25 µm; the solid body 1 at 0.25 µm and 0 at 10 nm)."""
    prof = PROFILES["300@40"]()
    st = noisy_stack(prof)
    assert S.reopen_fail_layers(S.stack_to_mesh(st, per_body=True, profile=prof), prof) == set()
    h = float(prof.layer_height_mm)                                     # a 30 µm flat jut on layer 10: it FAILs
    jut = [box(-0.1, -0.1, 0.1, 0.1)] * 10 + [box(-0.13, -0.1, 0.1, 0.1)] * 10
    bad = SectionStack(sections=jut, z_mm=[(k + 0.5) * h for k in range(20)], layer_height_mm=h, name="SYNTH_jut")
    from ajslice.pipeline import slice_sections
    own = S.fail_layers_of_statuses(H.layer_status_for(slice_sections(bad, prof))["statuses"])
    assert own and S.reopen_fail_layers(S.stack_to_mesh(bad, per_body=True, profile=prof), prof) == own
    monkeypatch.setattr(S, "MESH_MAX_COORDS", 10)                       # every tolerance is over the budget
    seen = []

    def at(fails_by_tol):
        # 2026-12-13 (1.9): the reopen check now passes a third argument (the offer gate's own slice, reused only for
        # the very same input); the fake takes it and, as before, fails the layers its tolerance says
        def fake(mesh, profile, known=None):
            rep = mesh.metadata["mesh_report"]
            tol = rep["section_tol_mm"]
            seen.append(tol)
            # v1.1 fix round 2 (F3): a layer's own tolerance — the layers rebuilt finer are in "layer_tol_mm"
            return fails_by_tol(lambda k: (rep.get("layer_tol_mm") or {}).get(k, tol))
        return fake
    monkeypatch.setattr(S, "reopen_fail_layers", at(lambda tol_of: {7} if tol_of(7) > 3e-4 else set()))
    m = S.verified_mesh(st, prof)
    # v1.1 fix round 2 (F3: the whole ladder down to 10 nm made the LFP jointed manta 146 MB): only the
    # failing layer and its neighbours are rebuilt exact, the rest stays at the coarse tolerance, the file re-checked
    assert seen == [1e-3, 1e-3] and m.metadata["mesh_report"]["section_tol_mm"] == 1e-3
    assert m.metadata["mesh_report"]["layer_tol_mm"] == {6: S.MESH_TOL_MM, 7: S.MESH_TOL_MM, 8: S.MESH_TOL_MM}
    assert "no FAIL layer the design does not have" in m.metadata["mesh_report"]["verified"]
    seen.clear()
    monkeypatch.setattr(S, "reopen_fail_layers", at(lambda tol_of: {3}))
    # v1.1 fix round 2 (F3): the exact 10 nm mesh is re-checked too, and one that still FAILs (its bad
    # layers rebuilt, checked again) is never returned for writing — it used to be passed unchecked ("exact sections")
    with pytest.raises(S.ExportRefused):
        S.verified_mesh(st, prof)
    assert seen[0] == 1e-3 and len(seen) >= 3
    seen.clear()
    m = S.verified_mesh(st, prof, design_fails={3})                     # the design's own FAIL layer: allowed
    assert seen == [1e-3] and m.metadata["mesh_report"]["section_tol_mm"] == 1e-3


# --------------------------------------------------------------------------- #
# the STL: the link pair from the real optimizer (QA's two xfails, here with the shift and the gap)
# --------------------------------------------------------------------------- #
def _pair(prof_key):
    from ajslice.tests.blind.test_v11_notes import _pair as qa_pair    # the blind QA's run, cached per process
    return qa_pair(prof_key)


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_link_pair_exports_its_real_bodies_and_reopens_like_the_design(prof_key):
    from ajslice.gui import design as D
    from ajslice.optimize import metrics as M
    prof, _orig, cands = _pair(prof_key)
    tenth = prof.line_width_mm / 10.0
    for label, nb in (("Solid body", 1), ("Jointed", 2)):         # v1.2 (B2, 2026-11-05): "Solid body (… bridged)"
        c = next(c for c in cands if (D.design_label(c) or "").startswith(label))
        mesh, how = D.design_mesh(c)
        assert how == "per_body" and D.mesh_is_current(mesh)
        data = D.stl_bytes(mesh)
        back = reload(data)
        r = S.mesh_report(back)
        assert (r["shells"], r["zero_volume_shells"], r["open_shells"], r["inward_shells"]) == (nb, 0, 0, 0), (label, r)
        assert back.is_watertight and back.is_winding_consistent and len(back.faces) == len(mesh.faces)
        assert S.read_design_header(back)["name"] == D.design_name(c)
        st2 = S.stack_from_mesh(back, prof, target_height_mm=D.design_height_mm(c))
        assert st2.n_layers == c.stack.n_layers and M.bodies(st2) == nb
        assert counts_of(st2, prof) == counts_of(c.stack, prof)          # 0 FAIL, the design's own WARN count
        assert np.allclose(centre(st2), centre(c.stack), atol=1e-6)      # QA: (3.6, 2.7) µm at 300-LFP
        bad = [k for k in range(c.stack.n_layers)
               if thicker_than(S.layer_geometry(c.stack, k), S.layer_geometry(st2, k), tenth)]
        assert not bad, (label, bad[:5])
        if nb == 2:                                                       # the joint's gap is still open
            g0 = D.joint_layers(Candidate(name="de", intent="preserve", ops=[], stack=c.stack))[0][1]
            g1 = D.joint_layers(Candidate(name="re", intent="preserve", ops=[], stack=st2))[0][1]
            assert g1 >= 0.99 * g0 and g1 >= 80.0, (g0, g1)


# --------------------------------------------------------------------------- #
# the GUI
# --------------------------------------------------------------------------- #
pytest.importorskip("PySide6")
from .test_gui_app import load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401
from .test_v10_gui_optimizer import run_sheet, sliced_mushroom, stub  # noqa: E402,F401
from .test_v11_gui import link_pair_candidate, use_first  # noqa: E402


def test_no_optimize_offer_on_an_optimized_design_but_on_the_failing_plain_stl(win, stub):
    from ajslice.gui import adapters as A
    sliced_mushroom(win)
    ps = win.ps
    assert H.status_counts(ps.statuses)["fail"] > 0
    assert win.inspector.verdict.prompt.isVisible()                       # a failing plain STL: offered
    v = A.verdict_for(ps.plan, ps.summary, ps.statuses, ps.ranges, ps.lean, stl_mode=True)
    assert v.optimize is not None
    assert A.verdict_for(ps.plan, ps.summary, ps.statuses, ps.ranges, ps.lean, stl_mode=True,
                         optimized=True).optimize is None
    # a design from the optimizer in this session — even one whose slice would draw the prompt — is never offered
    cand = Candidate(name="Solid support", intent="solid", ops=[OpReport(op="widen_below")], stack=None,
                     result=ps.result, mesh=ps.mesh)
    win.install_candidate(cand)
    settle(win)
    assert win.f2_is_design() and not win.inspector.verdict.prompt.isVisible()
    assert win.inspector.verdict._v.optimize is None
    win.dialogs.ask = lambda *a: "discard"


def test_no_optimize_offer_on_a_reopened_ajslice_export(win, tmp_path):
    from ajslice.io.stl import load_mesh
    exported = tmp_path / "SYNTH_mushroom_opt1.stl"
    exported.write_bytes(S.stl_bytes(load_mesh(MUSHROOM), header=S.design_header("SYNTH_mushroom_opt1")))
    for path, offered in ((exported, False), (MUSHROOM, True)):
        load(win, path)
        win.model_card.height.setValue(100.0)
        win.model_card._typed("height")
        settle(win)
        slice_and_wait(win)
        assert H.status_counts(win.ps.statuses)["fail"] > 0, path.name   # the same failing shape both times
        assert bool(getattr(win.model, "design", None)) is (not offered)
        assert win.inspector.verdict.prompt.isVisible() is offered, path.name
        assert (win.inspector.verdict._v.optimize is not None) is offered


def sliver_result(prof, n: int = 20):
    """A 200 µm block + a 0.49 µm² island on every layer (slicing noise): `slice_sections` drops the island."""
    from ajslice.pipeline import slice_sections
    h = float(prof.layer_height_mm)
    sec = MultiPolygon([box(-0.1, -0.1, 0.1, 0.1), box(0.15, 0.15, 0.15 + 7e-4, 0.15 + 7e-4)])
    st = SectionStack(sections=[sec] * n, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h, name="SYNTH_sliver")
    return slice_sections(st, prof, name="SYNTH_sliver")


@pytest.mark.parametrize("prof_key", list(PROFILES))
def test_slivers_below_the_share_are_told_honestly_and_make_no_offer(prof_key):
    from ajslice.gui import adapters as A
    from ajslice.optimize.candidates import diagnose
    from ajslice.ui import plain as P
    prof = PROFILES[prof_key]()
    res = sliver_result(prof)
    plan = res.plan
    assert any(f.code == "SUBTRACE" for f in plan.flags)
    st = H.layer_status_for(res)
    v = A.verdict_for(plan, res.summary(), st["statuses"], st["ranges"], list(res.lean_report or []), stl_mode=True,
                      reasons=diagnose(res).reasons)
    sl = [ln for ln in v.lines if ln.code == "SLIVER"]
    assert len(sl) == 1 and sl[0].severity == "info"
    assert sl[0].sentence == "20 tiny slivers, 9.8 µm² in total, are below one droplet and are skipped."
    assert not any("left out" in ln.sentence for ln in v.lines)
    assert not any(ln.code == "DETAIL" for ln in v.lines) and v.optimize is None
    info = A.sliver_info(plan)
    assert info["limit_um2"] == pytest.approx(P.SLIVER_TRACE_SHARE * prof.line_width_um ** 2)
    # one dropped contour that is a real part (above the share): the "left out" sentence is back, honestly
    L = plan.layers[3]
    L.dropped_polygons = list(L.dropped_polygons) + [box(0, 0, 0.01, 0.2)]
    L.dropped_subtrace = int(L.dropped_subtrace) + 1
    v2 = A.verdict_for(plan, res.summary(), st["statuses"], st["ranges"], [], stl_mode=True)
    assert not any(ln.code == "SLIVER" for ln in v2.lines)
    assert any("left out" in ln.sentence for ln in v2.lines)


def _skip(reason: str) -> dict:
    return {"output": "jointed", "chain": "Chevron joints", "reason": reason, "seconds": 181.2, "budget_s": 180.0,
            "text": "Jointed: stopped after 181 s — over its 180 s time budget (ours, this machine)." if reason == "time"
            else "Jointed: stopped at 3.1 GB — over its memory budget."}


def test_the_missing_half_shows_skipped_and_offers_the_unlimited_run_for_time_only(win, stub, monkeypatch):
    from ajslice.gui import optimizer as O
    sliced_mushroom(win)
    prof = win.settings.state().prof
    s = link_pair_candidate(prof, fused=True)
    calls: list = []

    def run_with(reason, *, keyword: bool, gate=None):
        class Run(list):
            pass
        r = Run([s])
        r.notes = ["Chevron joints: stopped — over its time budget (180 s)"]
        if reason:
            r.skipped = [_skip(reason)]
        if keyword:
            def fake(source, profile, *, chain_budget_s=180.0, **kw):
                calls.append(chain_budget_s)
                if gate is not None:                                     # the run is still going until the test
                    gate.wait(240)                                       # has read what the sheet shows meanwhile
                return r
        else:
            def fake(source, profile, **kw):
                calls.append("no keyword")
                return r
        monkeypatch.setattr(stub, "optimize", fake)
    # 1. before F1's merge: no `skipped`, no keyword — today's note, but never "at this size" for a time budget
    run_with(None, keyword=False)
    sh = run_sheet(win)
    mp = sh.missing_panes[0]
    assert mp.kind == "jointed" and "at this size" not in mp.why and "time budget" in mp.why
    assert mp.unlimited is None                                          # hidden until optimize() takes the keyword
    assert "1 candidate" in sh.summary.text() and "side by side" not in sh.summary.text()
    # v1.3 (2026-11-07), pinned wording changed: the line is ≤ 100 characters; the full sentence is its
    # tooltip. Was: assert "the solid body only — the jointed version is missing" in sh.summary.text()
    assert "the jointed version is missing" in sh.summary.text()
    assert "the solid body only — the jointed version is missing" in sh.summary.toolTip()
    # 2. F1's `skipped` with reason "time" and the keyword: its text, and the button
    run_with("time", keyword=True)
    sh.back.click()
    pump(0.05)
    sh.start()
    assert wait(lambda: sh.job is None, 240)
    pump(0.1)
    mp = sh.missing_panes[0]
    assert mp.why == _skip("time")["text"] and mp.unlimited is not None and mp.unlimited.isVisibleTo(sh)
    assert "several minutes" in mp.unlimited_note.text()
    assert calls[-1] == 180.0                                            # a normal run: the default budget
    before = dict(sh._run_prm)
    # 2026-11-15: the stub's run ends at once, in the app (a replaced optimize() cannot go to a process);
    # the sheet's poll (POLL_MS) then puts the finished run's note in place of the running one. Reading the note
    # after a fixed pump raced that poll on a loaded machine (the middle tier). The run now stays open until the note
    # is read — the same assertions, while the run is going, whatever the machine's load.
    gate = threading.Event()
    run_with("time", keyword=True, gate=gate)
    try:
        mp.unlimited.click()                                             # the same model / profile / intent, no limit
        pump(0.05)
        assert sh.job is not None and sh.job.running                     # read while the run goes
        assert "several minutes" in sh.proc_note.text() and sh.pages.currentIndex() == 0
    finally:
        gate.set()
    assert wait(lambda: sh.job is None, 240)
    assert calls[-1] is None and sh._run_prm == before
    # 3. another reason ("memory"): its text, no button
    run_with("memory", keyword=True)
    sh.back.click()
    sh.start()
    assert wait(lambda: sh.job is None, 240)
    pump(0.1)
    mp = sh.missing_panes[0]
    assert "memory" in mp.why and mp.unlimited is None
    # Qt-free: the reason helpers
    run = types.SimpleNamespace(skipped=[_skip("time")], notes=[])
    assert O.missing_for_time("jointed", run) and not O.missing_for_time("solid", run)
    assert O.missing_reason("solid", [], run).startswith("Not offered at this size")   # nothing about the solid body


def test_chain_budget_s_passes_through_the_worker_only_when_optimize_takes_it():
    from ajslice.optimize import worker as Wk
    got: dict = {}

    def new(source, profile, *, intent, target_height_mm, max_width_mm, allow_removal, progress=None, cancel=None,
            name=None, chain_budget_s=180.0):
        got["new"] = chain_budget_s
        return []

    def old(source, profile, *, intent, target_height_mm, max_width_mm, allow_removal, progress=None, cancel=None):
        got["old"] = "called"
        return []
    prm = dict(intent="solid", target_height_mm=0.1, max_width_mm=8.0, allow_removal=False, chain_budget_s=None)
    C_new = types.SimpleNamespace(optimize=new, diagnose=lambda *a, **k: None)
    C_old = types.SimpleNamespace(optimize=old, diagnose=lambda *a, **k: None)
    Wk.run_task(C_new, None, None, prm, "x")
    Wk.run_task(C_old, None, None, prm, "x")                             # no TypeError: the keyword is not sent
    assert got == {"new": None, "old": "called"}
    assert Wk.accepts_chain_budget(C_new) and not Wk.accepts_chain_budget(C_old)
    Wk.run_task(C_new, None, None, {k: v for k, v in prm.items() if k != "chain_budget_s"}, "x")
    assert got["new"] == 180.0                                           # not asked for: the optimizer's default


def test_the_export_question_uses_the_title_name(win, stub):
    sliced_mushroom(win)
    _sh, cand = use_first(win)
    name = win.ps.plan.name
    assert cand.name != name and name in win.windowTitle()
    asked = []
    win.dialogs.ask = lambda title, text, choices: (asked.append(text), "cancel")[1]
    assert win.confirm_unsaved("Opening another model") is False
    assert f"“{name}”" in asked[0] and cand.name not in asked[0]
    win.dialogs.ask = lambda *a: "discard"


def test_the_layer_panel_follows_watch_it_print(win):
    """QA note 4: the Eiffel's one-arc top layers play at tens of layers per second; the panel read "Layer 94" with the
    view at 183.  Here one vertical pillar (one small arc per layer) in a ±150 µm view plays ≈ 60 layers / s at ×16 —
    the old 40 ms debounce never fired during playback (lag up to 299 layers), the throttle follows (≤ 15, ours)."""
    win.set_source("param")
    card = win.struct_card
    card.kind.set_current("grid", emit=True)
    pump(0.05)
    card.grid_rows.setValue(1)
    card.grid_angles.setText("90")
    card.grid_layers.setValue(300)
    pump(0.05)
    win.generate()
    settle(win)
    n = win.ps.plan.n_layers
    assert n >= 300, n
    ws = win.ws
    ws.set_mode("layer")
    ws.set_layer(0)
    settle(win)
    ws.layer_view.vb.setRange(xRange=(-150, 150), yRange=(-150, 150), padding=0)
    pump(0.1)
    ws.set_print_speed(16)
    ws.set_watch_end(n - 1)
    ws.watch(True)
    samples = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60.0 and ws.print_state()["playing"]:
        pump(0.03)
        m = re.match(r"Layer ([\d,]+)", win.inspector.layer.title.text())
        samples.append((time.monotonic() - t0, int(ws.layer()), int(m.group(1).replace(",", "")) if m else -1))
    ws.stop_watch()
    moving = [s for s in samples if s[1] > 2]
    assert len(moving) >= 10, samples[:5]
    span = (moving[-1][1] - moving[0][1]) / max(1e-6, moving[-1][0] - moving[0][0])   # layers per second
    lag = [view - panel for _t, view, panel in moving]
    allowed = max(3, int(math.ceil(span * 0.4)))                          # 2–3 throttle intervals of playback
    assert span > 25.0, span                                            # faster than the old 40 ms debounce
    assert len({p for *_x, p in moving}) >= 5, "the panel did not move during playback"
    assert max(lag) <= allowed, (max(lag), allowed, span, moving[-5:])


def test_the_no_candidate_panel_says_each_sentence_once_and_names_no_cli_flag(win, stub):
    from ajslice.gui.optimizer import NoCandidate
    from PySide6.QtWidgets import QLabel
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    detail = ("At this size the scalloped edge (90 scallops, 17 µm apart) is finer than one printed line, so it "
              "prints as a smooth outline. Keeping 8 scallops needs the part ≈ 0.65 mm tall; all 90 need ≈ 7.3 mm.")
    run = types.SimpleNamespace(reasons=["The design prints at this size (no failing layer), but no redesign keeps its "
                                         "edge detail here: " + detail + " What could work: a larger size (about "
                                         "650 µm tall), allowing removal of material (--allow-removal)."], notes=[])
    env = [Reason(code="DETAIL", k0=0, k1=10, severity="warn",
                  detail={"plain": detail, "height_for_min_mm": 0.65})]
    sh.show_no_candidate(NoCandidate(env, sh.params(), run=run))
    labels = {id(w): w for w in sh.empty.findChildren(QLabel)}
    for i in range(sh.empty_lines.count()):
        w = sh.empty_lines.itemAt(i).widget()
        if w is not None:
            labels[id(w)] = w
    texts = [w.text() for w in labels.values() if w.text().strip()]
    blob = " ".join(texts)
    for needle in ("is finer than one printed line", "Keeping 8 scallops needs"):
        assert blob.count(needle) == 1, (needle, texts)
    # 2026-12-12 (1.9): the box is named "Also offer a trimmed design" (was "Allow removing material")
    assert "--" not in blob and "Also offer a trimmed design" in blob
    # v1.3 (2026-11-06): the height is on the estimate line; the button says "Test it"
    assert sh.empty_try.isVisible() and "650" in sh.empty_est.text() and sh.empty_try.text() == "Test it"
