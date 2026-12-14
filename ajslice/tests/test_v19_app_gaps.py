"""
1.9 — the app gaps carried from waves 5 and 6:

1. projects and undo keep the optimizer's intent, *Also offer a trimmed design* and *Allow elements that cannot print to
   be lost*; a project saved with the defaults is written as before and an older project opens with the defaults; a
   parametric result made from exactly the project's inputs is kept when the project opens (not generated again);
2. projects keep the Echem map's view (mode, C-rate, cut axis and position);
3. "Prints outside" is the share of what prints that lies outside the model (at most 100 %) — it was the area outside
   ÷ the model's area, which passed 100 % on a thickened design;
4. a stopped way-up check and stopped sensitivity re-slices end within a layer, not after a whole slice;
5. typing a wall porosity computes the Echem tab again once, when the typing pauses;
6. the math card's H* rows take the battery check's "Electrolyte D0 for H*" as edited;
7. the Echem tab's 3-D inset of an optimizer design takes the design's own mesh, not the original's skin.

Every model here is SYNTHETIC (fixtures, or made below: a grid of thin strokes); the third-party cat runs only when
AJSLICE_TEST_MODELS names its folder.  Numbers are ours.  Presets 300-LFP and 300.
"""
from __future__ import annotations

import json
import os
import re
import time
import types
import zipfile
from pathlib import Path

import pytest
import shapely

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize import find_size as FS  # noqa: E402
from ajslice.optimize import metrics as MX  # noqa: E402
from ajslice.optimize.contracts import Candidate, SectionStack  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HOOKED = REPO / "fixtures" / "synthetic_v170" / "SYNTH_v170_hooked.stl"
MUG = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_mug.stl"
MUG_BOX = (2.0, 2.0, 0.06)                       # test_v16_wpH's flat cup (its wall about two lines)
PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]
#: a stopped worker's thread ends within this (s) — a layer of these small slices takes well under it [ASSUMED]
STOP_BOUND_S = 1.0


def prof(preset: str) -> ProcessProfile:
    return ProcessProfile.from_nozzle(300 if preset == "300" else preset)


def thin_grid(p: ProcessProfile, n_lines: int = 5, w_mm: float = 0.012, span_mm: float = 1.2,
              n_layers: int = 20) -> SectionStack:
    """SYNTHETIC: a grid of `n_lines` × 2 strokes `w_mm` wide across `span_mm` — thinner than a line, so thickening
    them prints many times their own area."""
    parts = []
    for i in range(n_lines):
        x = -span_mm / 2 + i * span_mm / (n_lines - 1)
        parts.append(shapely.box(x - w_mm / 2, -span_mm / 2, x + w_mm / 2, span_mm / 2))
        parts.append(shapely.box(-span_mm / 2, x - w_mm / 2, span_mm / 2, x + w_mm / 2))
    g = shapely.union_all(parts)
    h = p.layer_height_mm
    return SectionStack(sections=[g] * n_layers, z_mm=[(k + 0.5) * h for k in range(n_layers)], layer_height_mm=h)


def _thickened(p: ProcessProfile, orig: SectionStack):
    """The strokes thickened by the optimizer's own operator, sliced and scored as the optimizer scores a design."""
    from ajslice.optimize.pattern import thicken_strokes
    from ajslice.pipeline import slice_sections
    thick, rep = thicken_strokes(orig, p, intent="preserve")
    res = slice_sections(thick, p, name="SYNTH thickened")
    m = MX.compare(orig, thick, profile=p, result=res, with_elements=False)
    return Candidate(name="Thicker strokes (SYNTH)", intent="preserve", ops=[rep], stack=thick, metrics=m, result=res)


def _share_in(text: str) -> float:
    """The percent after "Prints outside" / before " outside" in a line ("under 1 %" → 0.5)."""
    m = re.search(r"(under 1|\d[\d,]*) %", text)
    assert m, text
    return 0.5 if m.group(1) == "under 1" else float(m.group(1).replace(",", ""))


# --------------------------------------------------------------------------- #
# 3. Prints outside: a share of what prints, at most 100 %
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_the_share_outside_is_read_from_the_two_ratios():
    assert MX.outside_share(None) is None and MX.outside_share({}) is None
    assert MX.outside_share({"printed_outside": 0.0, "left_unprinted": 0.4}) == 0.0
    # what prints = outside + the model's area printed: 0.123 / (0.123 + 1 − 0.031)
    assert MX.outside_share({"printed_outside": 0.123, "left_unprinted": 0.031}) == pytest.approx(0.123 / 1.092)
    big = {"printed_outside": 16.98, "left_unprinted": 0.0}            # a thickened lattice: 17 × the model's area
    assert MX.outside_share(big) == pytest.approx(16.98 / 17.98) and MX.outside_share(big) < 1.0
    assert MX.outside_share({"printed_outside": 2.0, "left_unprinted": 1.0}) == 1.0    # nothing of it printed


@pytest.mark.parametrize("preset", PRESETS)
def test_a_thickened_design_reads_a_share_at_most_100_percent(preset):
    """The strokes thickened print about ten times their own area outside them (the old figure read "988 %"); every
    place the app shows the number now shows the share of what prints, ≤ 100 %, the area multiple in the tooltip."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ajslice.gui import optimizer as OPT
    from ajslice.gui import viewdata as VD
    from ajslice.optimize.stack import stack_to_mesh
    QApplication.instance() or QApplication([])
    p = prof(preset)
    orig = thin_grid(p)
    cand = _thickened(p, orig)
    dv = MX.deviation_of(cand.metrics)
    assert dv is not None and dv["printed_outside"] > 1.0, dv           # the ratio passes 100 % here …
    share = MX.outside_share(dv)
    assert 0.5 < share <= 1.0
    # … the compare card's line, its tooltip and the scores dropdown say the share
    line = OPT.deviation_line(cand.metrics)
    assert line.startswith(OPT.DEVIATION_PREFIX) and _share_in(line) <= 100.0
    assert _share_in(line) == pytest.approx(round(100 * share))
    tip = OPT.deviation_tip(cand.metrics)
    assert "of what it prints lies outside the original" in tip and f"{dv['printed_outside']:.2g} ×" in tip
    rows = dict(OPT.score_rationale(cand.metrics).rows)
    assert _share_in(rows["Prints outside"]) <= 100.0 and "of what prints" in rows["Prints outside"]
    pane = OPT.CandidatePane("Thicker strokes", candidate=cand, gl=False)
    shown = [w._text.text() for w in pane.score_rows if w._text.text().startswith(OPT.DEVIATION_PREFIX)]
    assert shown == [line]
    pane.deleteLater()
    # Find a size: the row's words and its warning (the warning's limit is the ratio, unchanged)
    assert _share_in(FS.deviation_line(dv)) <= 100.0
    warn = FS.deviation_warning(dv)
    assert bool(warn) == (dv["printed_outside"] > FS.OUTSIDE_MAX) and (not warn or _share_in(warn) <= 100.0)
    assert "of it lies outside the model" in FS.deviation_tip(dv)
    # the build-up view's map against the original's skin: the same reading
    om = VD.PlanData(cand.result.plan, (), mesh=stack_to_mesh(orig, profile=p)).outside_map()
    assert om.printed_outside > 1.0 and 0.0 < om.outside_share <= 1.0


@pytest.mark.slow
def test_the_cat_thickened_reads_a_share_at_most_100_percent():
    """The third-party cat (one body, thin struts) at 500 µm, 300-LFP, its strokes thickened as the Preserve design's
    operator does: the ratio passes 100 % by far; the card says a share ≤ 100 %."""
    folder = os.environ.get("AJSLICE_TEST_MODELS")
    cat = Path(folder) / "cat.stl" if folder else None
    if cat is None or not cat.is_file():
        pytest.skip("AJSLICE_TEST_MODELS does not name a folder with cat.stl")
    import trimesh
    from ajslice.gui import optimizer as OPT
    from ajslice.optimize.stack import stack_from_mesh
    p = prof("300-LFP")
    orig = stack_from_mesh(trimesh.load(str(cat), force="mesh"), p, target_height_mm=0.5)
    cand = _thickened(p, orig)
    dv = MX.deviation_of(cand.metrics)
    assert dv is not None and dv["printed_outside"] > 1.0, dv
    assert _share_in(OPT.deviation_line(cand.metrics)) <= 100.0


# --------------------------------------------------------------------------- #
# 4. a stop reaches the way-up check and the sensitivity re-slices within a layer
# --------------------------------------------------------------------------- #
def _stop_after(fn, args, kw, wait_s: float, extra=()) -> float:
    """Run `fn` as the app does (a `tasks.ThreadJob`), stop it after `wait_s`; the seconds its thread took to end."""
    from ajslice.gui import tasks as TK
    job = TK.ThreadJob(fn, *args, name="test-stop", **kw)
    t0 = time.monotonic()
    while job.running and time.monotonic() - t0 < wait_s:
        time.sleep(0.01)
    assert job.running, "the work ended before the stop: the test needs a longer slice"
    t1 = time.monotonic()
    job.cancel()
    for t in extra:
        t.cancel()
    assert job.join(60)
    return time.monotonic() - t1


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_a_stop_reaches_the_way_up_check_and_the_sensitivity_within_a_layer(preset):
    pytest.importorskip("PySide6")
    import trimesh
    from ajslice import orient as O
    from ajslice.gui import tasks as TK
    from ajslice.gui.inspector import sensitivity_results
    from ajslice.gui.stl_panel import orient_check
    p = prof(preset)
    mesh = trimesh.load(str(HOOKED), force="mesh")
    s = 0.6 / float(mesh.extents[2])                       # 600 µm tall: each way-up slice runs for seconds here
    # the way-up check: inside its confirming slices (it scores the ways up first, in well under a second)
    assert _stop_after(orient_check, (mesh.copy(), p, s, True), {}, 1.5) < STOP_BOUND_S
    scaled = mesh.copy()
    scaled.apply_scale(s)
    # the re-slices stopped by the job alone (a newer request, the window's close) and with the inspector's token
    assert _stop_after(sensitivity_results, (scaled, p), {"as_set": 0}, 1.5) < STOP_BOUND_S
    from ajslice.progress import CancelToken
    tok = CancelToken()
    assert _stop_after(sensitivity_results, (scaled, p), {"as_set": 0, "cancel": tok}, 1.5, (tok,)) < STOP_BOUND_S
    # a stop that is not asked changes nothing: the way-up answer with the job's stop equals the plain one
    small = 0.15 / float(mesh.extents[2])
    plain = O.suggest(mesh, p, scale=small, confirm=True, layer_limit=3000,
                      not_confirmed_reason="too big to slice without asking")
    live = orient_check(mesh, p, small, True, cancel_token=TK.CancelToken())
    key = (lambda sug: (sug.reason, None if sug.best is None else (sug.best.pose.text(), sug.best.fail, sug.best.warn),
                        [(c.pose.text(), c.fail, c.warn, c.n_layers) for c in sug.checked]))
    assert key(live) == key(plain)


@pytest.mark.tier0
def test_the_slice_stop_is_any_of_its_tokens_and_raises_the_pipelines_cancel():
    pytest.importorskip("PySide6")
    from ajslice.gui import tasks as TK
    from ajslice.progress import Cancelled, CancelToken, stop_requested
    a, b = TK.CancelToken(), CancelToken()
    st = TK.SliceStop(a, None, b)
    assert not st.cancelled and not st() and not stop_requested(st)
    st.check()
    b.cancel()
    assert st.cancelled and stop_requested(st)
    with pytest.raises(Cancelled):
        st.check()
    st2 = TK.SliceStop(a)
    a.cancel()
    assert st2.cancelled


# --------------------------------------------------------------------------- #
# 5., 6. the Echem tab: the porosity recomputes once; the H* rows take the edited D0
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(params=PRESETS)
def page(qapp, request):
    from ajslice import lattice as L
    from ajslice.gui.echem_page import EchemPage
    p = prof(request.param)
    plan = L.lattice("truss", p, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")
    pg = EchemPage(gl=False)
    pg.resize(1300, 1400)
    pg.set_design(plan, p)
    pg.refresh()
    assert pg.wait_idle(120)
    yield pg
    pg.shutdown()


def _pump(seconds: float) -> None:
    from PySide6.QtCore import QCoreApplication, QEventLoop
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.005)


def test_the_wall_porosity_recomputes_once_after_typing(page):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from ajslice.gui import echem_page as EP
    calls = []
    real = page.refresh
    page.refresh = lambda: (calls.append(page._eps()), real())[1]
    page.eps_wall.setFocus()
    page.eps_wall.selectAll()
    QTest.keyClicks(page.eps_wall, "0.35")                # four keystrokes, each a valid value on the way
    assert calls == [] and page.battery._overrides["eps_wall"] == pytest.approx(0.35)   # the table follows at once
    _pump(EP.COMMIT_MS / 1000.0 + 0.4)
    assert calls == [pytest.approx(0.35)]                 # once, after the pause
    assert page.wait_idle(120) and page.info["eps_wall"] == pytest.approx(0.35)
    # typed again and Enter: computed at once (no pause waited for), still once
    page.eps_wall.selectAll()
    QTest.keyClicks(page.eps_wall, "0.3")
    QTest.keyClick(page.eps_wall, Qt.Key.Key_Return)
    assert len(calls) == 2 and calls[-1] == pytest.approx(0.3)
    _pump(EP.COMMIT_MS / 1000.0 + 0.4)
    assert len(calls) == 2
    # set by a project / undo: at once
    page.apply_echem_state(dict(page.echem_state(), eps_wall=0.25))
    assert len(calls) == 3 and calls[-1] == pytest.approx(0.25)
    assert page.wait_idle(120)


def _hstar_um(page) -> dict:
    out = {}
    for r in page._math_rows:
        if r["key"].startswith("hstar_"):
            m = re.search(r"= <b>([\d,]+) µm</b>", r["html"])
            out[r["key"]] = float(m.group(1).replace(",", ""))
    return out


def test_the_h_star_rows_follow_the_d0_edit(page):
    from PySide6.QtCore import Qt
    from ajslice.battery import params as BP
    h0 = _hstar_um(page)
    assert h0 and "hstar_1C" in h0
    d0 = float(BP.values({})["d0_panel"])
    deff_tip = next(r["tip"] for r in page._math_rows if r["key"] == "deff")
    assert "Electrolyte D0 for H*" in deff_tip
    before = page.echem_state()
    row = next(i for i in range(page.battery.ptable.rowCount())
               if page.battery.ptable.item(i, 1).data(Qt.ItemDataRole.UserRole) == "d0_panel")
    page.battery.ptable.item(row, 1).setText(f"{4 * d0:g}")             # a test input: four times the default
    h1 = _hstar_um(page)
    for k, v in h0.items():                                             # H* ∝ √D0: twice as thick (rounded µm)
        assert h1[k] == pytest.approx(2.0 * v, abs=2.0), (k, v, h1[k])
    assert page.echem_state()["params"].get("d0_panel") == pytest.approx(4 * d0)
    page.apply_echem_state(before)                                      # undo / a project puts it back
    assert _hstar_um(page) == h0


# --------------------------------------------------------------------------- #
# the window: 1. the optimizer's choices and the parametric result; 2. the Echem map's view; 7. the inset's mesh
# --------------------------------------------------------------------------- #
try:                                                   # the offscreen window's fixtures
    from .test_gui_app import win  # noqa: F401
except Exception:                                      # noqa: BLE001 — no PySide6: the window tests skip
    win = None


def _project_json(path) -> dict:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("project.json"))


def _rewrite(path: Path, edit) -> None:
    """The project at `path` written again with its project.json passed through `edit` (an older project)."""
    from ajslice.gui.project import read_project, write_project
    proj = read_project(path)
    data = edit(dict(proj.data))
    members = {n: b for n, b in proj.members("").items() if n != "project.json" and b is not None}
    write_project(path, data, members)


def _click(w) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(8, w.height() // 2))


def test_projects_keep_the_optimizer_choices_and_the_parametric_result(win, monkeypatch):
    from ajslice.gui import undo as U
    from ajslice.gui.optimizer import LOSS_LABEL, TRIM_LABEL
    from .test_gui_app import pump, settle, wait
    assert U.optimizer_state(win) == {"work_budget": False}                  # the defaults: as before
    win._ensure_opt_sheet()
    sh = win._opt_sheet
    sh.open_sheet()
    pump(0.05)
    # each choice is an undo step
    _click(sh.intent.button("solid"))
    pump(0.1)
    assert sh.intent.current() == "solid" and win.undo.stack.undo_text() == "Optimizer intent"
    _click(sh.allow)
    pump(0.1)
    assert sh.allow.isChecked() and win.undo.stack.undo_text() == f"{TRIM_LABEL} on"
    _click(sh.lose)
    pump(0.1)
    assert not sh.lose.isChecked() and win.undo.stack.undo_text() == f"{LOSS_LABEL} off"
    win.do_undo()
    assert sh.lose.isChecked()
    win.do_redo()
    assert not sh.lose.isChecked()
    want = {"work_budget": False, "intent": "solid", "allow_removal": True, "allow_loss": False}
    assert U.optimizer_state(win) == want
    prm = sh.params()
    assert prm["intent"] == "solid" and prm["allow_removal"] is True and prm["allow_loss"] is False
    sh.close_sheet()
    # a parametric result, saved with the project
    win.set_source("param")
    win.struct_card.kind.set_current("wavy", emit=True)
    pump(0.02)
    win.generate()
    settle(win)
    ps0 = win.param_result()
    assert ps0 is not None and win.param_fresh()
    assert win.save_project_as()
    proj = win.project_path
    assert _project_json(proj)["optimizer"] == want
    # the sheet back to its defaults, then the project opened: its choices come back; the result on screen was made
    # from exactly the project's inputs, so it stays — no Generate runs
    U.apply_optimizer_state(win, None)
    assert (sh.intent.current(), sh.allow.isChecked(), sh.lose.isChecked()) == ("preserve", False, True)
    started = []
    real = win._start_generate
    monkeypatch.setattr(win, "_start_generate", lambda *a, **k: (started.append(a), real(*a, **k))[1])
    win.open_project(proj)
    assert wait(lambda: not win._g3_loading, 60)
    settle(win)
    assert (sh.intent.current(), sh.allow.isChecked(), sh.lose.isChecked()) == ("solid", True, False)
    assert win.param_result() is ps0 and started == [] and win.param_fresh()
    # an older project (no "optimizer"): the defaults
    _rewrite(proj, lambda d: {k: v for k, v in d.items() if k != "optimizer"})
    win.open_project(proj)
    assert wait(lambda: not win._g3_loading, 60)
    settle(win)
    assert (sh.intent.current(), sh.allow.isChecked(), sh.lose.isChecked()) == ("preserve", False, True)
    assert U.optimizer_state(win) == {"work_budget": False}
    # the defaults: the project does not name the optimizer (as before)
    assert win.save_project() and "optimizer" not in _project_json(proj)


@pytest.mark.tier0
def test_a_sheet_made_later_takes_the_kept_choices():
    """Before the sheet is made the window keeps a project's choices (`_opt_choices`); an unknown intent falls back."""
    from ajslice.gui import undo as U
    w = types.SimpleNamespace(_opt_sheet=None)
    U.apply_optimizer_state(w, {"work_budget": True, "intent": "solid"})
    assert U.optimizer_state(w, full=True) == {"work_budget": True, "intent": "solid", "allow_removal": False,
                                               "allow_loss": True}
    assert U.optimizer_state(w) == {"work_budget": True, "intent": "solid"}
    U.apply_optimizer_state(w, {"intent": "nonsense", "allow_loss": False})
    assert U.optimizer_state(w) == {"work_budget": False, "allow_loss": False}


def test_projects_keep_the_echem_map_view(win):
    from .test_gui_app import pump, settle, wait
    win.set_source("param")
    win.struct_card.kind.set_current("wavy", emit=True)
    pump(0.02)
    win.generate()
    settle(win)
    page = win.ws.echem_page()
    win._echem_hook()
    page.refresh()
    assert page.wait_idle(120)
    assert win.echem_view_capture() is None                    # the defaults: nothing saved
    win._g3_recovery_dirty = False
    _click(page.mode_seg.button("pen"))
    pump(0.05)
    page.rate_box.setCurrentIndex(page.rate_box.findData(2.0))          # 2C, one of the page's default rates
    _click(page.axis.button("y"))
    page.pos.setValue(40)
    pump(0.05)
    assert win._g3_recovery_dirty                              # the recovery file follows a view change
    view = {"mode": "pen", "c_rate": 2.0, "axis": "y", "pos": 0.2}
    assert page.view_state() == view
    assert page.wait_idle(120)
    assert win.save_project_as()
    proj = win.project_path
    assert _project_json(proj)["echem_view"] == view
    page.apply_view_state(None)
    assert page.view_state() == page.default_view_state() and page.mode() == "tau"
    win.open_project(proj)
    assert wait(lambda: not win._g3_loading, 60)
    settle(win)
    assert page.view_state() == view and page.mode() == "pen" and page.c_rate() == 2.0
    assert page.wait_idle(120) and page.state()["c_rate"] == 2.0
    # an older project (no "echem_view"): the defaults
    _rewrite(proj, lambda d: {k: v for k, v in d.items() if k != "echem_view"})
    win.open_project(proj)
    assert wait(lambda: not win._g3_loading, 60)
    settle(win)
    assert page.view_state() == page.default_view_state()
    assert page.wait_idle(120)


def test_the_inset_of_an_optimizer_design_takes_the_designs_mesh(win):
    """After *Use this design* the build-up's ghost is the original's skin (as before); the Echem inset gets the
    design's own mesh — on a page made before the design (show_plan) and on one made after (the workspace's pick)."""
    import trimesh
    from ajslice.gui.workspace import Workspace
    from ajslice.optimize.stack import stack_from_mesh, stack_to_mesh
    from ajslice.pipeline import slice_sections
    from .test_gui_app import load, settle
    from .test_v16_wpH import filled
    win.settings.set_nozzle(300)
    load(win, MUG)
    settle(win)
    page = win.ws.echem_page()
    mug = trimesh.load(str(MUG))
    p = win.settings.state().prof
    full = filled(stack_from_mesh(mug, p, box_mm=MUG_BOX, separate_z=True))
    design_mesh = stack_to_mesh(full, profile=p)
    cand = Candidate(name="Solid support", intent="solid", ops=[], stack=full, result=slice_sections(full, p),
                     mesh=design_mesh)
    win.install_candidate(cand)
    settle(win)
    ps = win._plans["stl"]
    assert ps.mesh is design_mesh
    pd = win.ws.pd
    assert pd.mesh is not design_mesh and pd.part_mesh is design_mesh       # the ghost: the skin; the inset: the design
    assert page._part_mesh_now() is design_mesh
    page.refresh()
    assert page.wait_idle(120) and page._inset_for is not None and page._inset_for[1] is design_mesh
    assert Workspace._inset_mesh(pd) is design_mesh                         # what a page made later is given
    assert Workspace._inset_mesh(types.SimpleNamespace(mesh=mug)) is mug   # any other plan: the ghost's mesh
