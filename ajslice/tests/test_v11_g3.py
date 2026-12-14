"""
v1.1 Phase 3: project files + undo / redo, the optimizer in its own process, diagnostics
(docs/PLAN_v1.1.md D1, D3, D7).

SYNTHETIC fixtures only (fixtures/synthetic, fixtures/optimizer/synthetic).  The optimizer runs are the real
`candidates.optimize` on SYNTH_mushroom at a 60 µm envelope (≈ 3 s, 2 candidates) — in the spawned worker.
Run under xvfb with the other GUI tests (one process).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt, QTimer  # noqa: E402

from ajslice.gui import project as PRJ  # noqa: E402
from ajslice.gui import undo as U  # noqa: E402
from ajslice.optimize import worker as WK  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402
from ajslice.ui import jobs as J  # noqa: E402

from .test_gui_app import StubDialogs, _ws_class, pump, qapp, settle, slice_and_wait, wait  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
SYNTH = ROOT / "fixtures" / "synthetic"
MUSHROOM = ROOT / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"
BOWL = SYNTH / "SYNTH_bowl60_w50_h100.stl"
TILT = SYNTH / "SYNTH_cyl_tilt30_d60_h400.stl"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class AskDialogs(StubDialogs):
    """StubDialogs + the questions (`ask`): answers are queued per title word, else the given default; every question
    is recorded."""

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        self.asked: list = []
        self.answers: list = []
        self.default = "cancel"
        self.save_to: list = []

    def ask(self, title, text, choices):
        self.asked.append((title, text, [k for k, _ in choices]))
        if self.answers:
            return self.answers.pop(0)
        keys = [k for k, _ in choices]
        return self.default if self.default in keys else keys[-1]

    def save_path(self, title, start, filt):
        if self.save_to:
            p = Path(self.save_to.pop(0))
            p.parent.mkdir(parents=True, exist_ok=True)
            self.saved.append(p)
            return str(p)
        return super().save_path(title, start, filt)


def make_win(tmp_path: Path, monkeypatch, name: str = "prefs"):
    from ajslice.gui.window import MainWindow, Prefs
    prefs = Prefs(QSettings(str(tmp_path / f"{name}.ini"), QSettings.Format.IniFormat))
    w = MainWindow(theme="dark", prefs=prefs, workspace_factory=_ws_class(monkeypatch))
    w.dialogs = AskDialogs(tmp_path)
    w.resize(1600, 960)
    w.show()
    pump(0.1)
    return w


def close_win(w) -> None:
    w.dialogs.default = "discard"
    sh = getattr(w, "_opt_sheet", None)
    if sh is not None and sh.job is not None and sh.job.running:
        sh.job.cancel()
        wait(lambda: not sh.job.running if sh.job is not None else True, 10)
    if w.job is not None and w.job.running:
        w.job.cancel()
        wait(lambda: not w.job.running, 20)
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(0.05)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    w = make_win(tmp_path, monkeypatch)
    yield w
    close_win(w)


def load(win, path: Path, confirm: bool = True) -> None:
    if confirm:
        win.settings.confirm.setChecked(True)
    win.open_model(str(path))
    assert wait(lambda: win.model is not None and win.model.disp == Path(path).name, 30)
    settle(win)


def user_edit(win, field, text: str) -> None:
    """A user's typing in a field (a key event first: the recorder's baseline), one step."""
    from PySide6.QtTest import QTest
    field.setFocus()
    pump(0.02)
    field.selectAll()
    QTest.keyClicks(field, text)
    pump(0.1)


def user_click(win, widget) -> None:
    from PySide6.QtTest import QTest
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
    pump(0.1)


def sliced_mushroom(win, height_um: float = 100.0) -> None:
    load(win, MUSHROOM)
    win.model_card.height.setValue(height_um)
    win.model_card._typed("height")
    settle(win)
    slice_and_wait(win)


def run_sheet(win, height_um: float = 60.0, hook: str = ""):
    win.open_optimizer()
    sh = win._opt_sheet
    assert sh is not None and sh.isVisible()
    sh.height.setValue(height_um)
    sh._test_hook = hook
    sh.start()
    assert sh.job is not None and sh.cancel.isVisible()
    return sh


def finish(sh, timeout: float = 240.0) -> None:
    assert wait(lambda: sh.job is None, timeout), sh.progress.text()
    pump(0.1)


def use_first(win):
    sh = run_sheet(win)
    finish(sh)
    assert sh.candidates, "the real optimizer gave no candidate for the mushroom at 60 µm"
    cand = sh.candidates[0]
    pane = next(p for p in sh.panes if getattr(p, "candidate", None) is cand)
    pane.use.click()
    pump(0.3)
    settle(win)
    return sh, cand


def mushroom_profile(nozzle=300, crit=40.0):
    vals = {"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": crit} if nozzle == 300 else {}
    return H.build_profile(nozzle, vals, confirmed=H.CRITICAL_USER_FIELDS)


# --------------------------------------------------------------------------- #
# D3 — the optimizer in its own process
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("nozzle,crit", [(300, 40.0), ("300-LFP", None)])
def test_worker_is_spawned_and_matches_the_in_process_result(qapp, nozzle, crit):
    """Spawn context (every OS); a SYNTHETIC fixture's candidates from the worker = the in-process run: names, FAIL
    counts, volume to 1e-6 — at the app's 300 / 40° and at 300-LFP (55°)."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize import candidates as C
    assert WK.get_context().get_start_method() == "spawn"
    assert WK.resolve_target() == ("ajslice.optimize.candidates", "")
    mesh = load_mesh(MUSHROOM)
    prof = mushroom_profile(nozzle, crit or 40.0)
    prm = dict(intent="preserve", target_height_mm=0.06, max_width_mm=8.0, allow_removal=False)
    job = WK.start(mesh, prof, prm, "SYNTH_mushroom")
    assert isinstance(job, WK.WorkerJob) and not job.in_process and job.pid != os.getpid()
    assert job.wait(240) and job.status == "done", (job.status, job.error, job.log_tail())
    ref = WK.run_task(C, mesh, prof, prm, "SYNTH_mushroom")
    got = job.result
    assert [c.name for c in got["raw"]] == [c.name for c in ref["raw"]]
    assert got["fail_layers"] == ref["fail_layers"]
    for a, b in zip(got["raw"], ref["raw"]):
        assert abs(a.metrics.volume_ratio - b.metrics.volume_ratio) < 1e-6
        assert abs(a.metrics.volume_iou - b.metrics.volume_iou) < 1e-6
        assert a.result.plan.n_layers == b.result.plan.n_layers
        assert a.result.plan.predicted_features() == b.result.plan.predicted_features()
    assert job.started_s is not None and job.started_s < 30.0          # the interpreter was up quickly
    assert got["peak_rss_mb"] > 0 and job.result_bytes > 0
    assert not mp.active_children()


def test_worker_cancel_ends_the_process_within_3_s_and_leaves_no_orphan(qapp):
    from ajslice.io.stl import load_mesh
    job = WK.start(load_mesh(MUSHROOM), mushroom_profile(), dict(intent="preserve", target_height_mm=0.06,
                                                                 max_width_mm=8.0, allow_removal=False),
                   "x", test_hook="hang")
    assert wait(lambda: job.n_events > 0, 60)                       # it is running (the hook said so)
    proc = job.proc
    t0 = time.monotonic()
    assert job.cancel()
    assert job.wait(3.0), "cancel took longer than 3 s"
    assert time.monotonic() - t0 < 3.0
    assert job.status == "cancelled" and job.result is None
    assert not proc.is_alive()
    assert not mp.active_children()


@pytest.mark.parametrize("hook,code", [("raise", 1), ("exit9", 9)])
def test_a_crashing_worker_shows_the_message_and_the_app_keeps_running(win, hook, code):
    sliced_mushroom(win)
    sh = run_sheet(win, hook=hook)
    finish(sh, 60)
    txt = sh.error._text.text()
    assert sh.error.isVisible() and f"stopped unexpectedly (exit code {code})" in txt and "the app is fine" in txt
    from PySide6.QtWidgets import QLabel
    lines = [w.text() for i in range(sh.crash_lines.count()) for w in [sh.crash_lines.itemAt(i).widget()]
             if isinstance(w, QLabel)]
    assert any("last lines" in t for t in lines) and len(lines) >= 2, lines
    assert not sh.candidates and sh.run.isVisible() and not sh.cancel.isVisible()
    # the app is fine: the window still edits, slices and has no worker left
    assert win.isVisible() and not mp.active_children()
    f = win.settings._rows["clearance_um"].field
    user_edit(win, f, "70")
    assert f.value() == 70.0 and win.a_undo.isEnabled()


def test_the_window_stays_usable_while_the_worker_runs(win):
    """A timer on the GUI thread keeps ticking; the settings and the other source work; the sheet's own controls are
    disabled except Cancel; the sheet can be closed and the run goes on (the status bar says so)."""
    sliced_mushroom(win)
    ticks = []
    t = QTimer()
    t.setInterval(50)
    t.timeout.connect(lambda: ticks.append(time.monotonic()))
    t.start()
    sh = run_sheet(win, hook="hang")
    assert wait(lambda: sh.job is not None and sh.job.n_events > 0, 60)
    t0 = time.monotonic()
    pump(2.0)
    n = sum(1 for x in ticks if x >= t0)
    assert n >= 25, f"the GUI thread ticked {n} times in 2 s"
    assert not sh.height.isEnabled() and not sh.intent.isEnabled() and not sh.allow.isEnabled()
    assert sh.cancel.isEnabled() and sh.cancel.isVisible()
    sh.close_sheet()
    pump(0.7)
    assert sh.job is not None and sh.job.running                       # closing the sheet does not stop it
    assert "optimizing" in win.statusbar_w.job.text()
    win.set_source("param")                                            # the other source works
    pump(0.2)
    assert win.source == "param"
    win.set_source("stl")
    f = win.settings._rows["clearance_um"].field
    user_edit(win, f, "65")
    assert f.value() == 65.0
    win.open_optimizer()                                               # back: the same run, still going
    assert win._opt_sheet.job is sh.job
    sh.cancel.click()
    finish(sh, 10)
    assert "cancelled" in sh.error._text.text().lower()
    t.stop()


def test_a_second_run_asks_to_cancel_the_first(win):
    sliced_mushroom(win)
    sh = run_sheet(win, hook="hang")
    first = sh.job
    assert wait(lambda: first.n_events > 0, 60)
    win.dialogs.answers = ["keep"]
    sh.start()
    assert win.dialogs.asked[-1][2] == ["restart", "keep"] and sh.job is first and first.running
    win.dialogs.answers = ["restart"]
    sh._test_hook = ""
    sh.start()
    assert first.status == "cancelled" and sh.job is not first
    finish(sh)
    assert sh.candidates


def test_the_in_process_fallback_says_why(win, monkeypatch):
    """A replaced optimize (a test's closure) cannot run in a new interpreter: the run stays in the app and the sheet
    says so in one line."""
    import importlib
    C = importlib.import_module("ajslice.optimize.candidates")
    real = C.optimize
    calls = []

    def spy(source, profile, **kw):
        calls.append(1)
        return real(source, profile, **kw)
    monkeypatch.setattr(C, "optimize", spy)
    assert WK.resolve_target()[0] is None
    sliced_mushroom(win)
    sh = run_sheet(win)
    assert sh.job.in_process and "Ran inside the app" in sh.proc_note.text()
    finish(sh)
    # v1.3 fix round (2026-11-07): where a finished run ran is the candidates line's tooltip, not a line of its own.
    # Was: assert … sh.cmp_note.isVisible() and "Ran inside the app" in sh.cmp_note.text()
    assert calls and sh.candidates and not sh.cmp_note.isVisible() and "Ran inside the app" in sh.summary.toolTip()


def test_an_empty_result_keeps_why_reasons_suggestions_and_notes(win):
    """The empty `Candidates` carries `why`, `reasons`, `suggestions` and `notes`: they come back from the
    worker and the sheet says why (the worker returns the optimizer's own class, pickled)."""
    from PySide6.QtWidgets import QLabel
    sliced_mushroom(win)
    sh = run_sheet(win, hook="empty")
    job = sh.job
    finish(sh, 60)
    raw = job.result["raw"]
    assert type(raw).__name__ == "Candidates" and not list(raw)
    assert raw.why.startswith("test: no redesign") and raw.reasons == [raw.why]
    assert raw.suggestions == ["a larger size"] and raw.notes == ["test: a chain stopped (on purpose)"]
    assert sh.empty.isVisible()
    txt = " ".join(w.text() for w in sh.empty.findChildren(QLabel) if w.isVisibleTo(sh.empty))
    assert "test: no redesign prints at this size" in txt and "What could work" in txt


def test_the_articulated_pair_and_its_per_body_mesh_survive_the_worker_and_the_project(qapp):
    """SYNTH_link_pair at 500 µm, the 300 / 40°: both outputs (Jointed and Solid body) come back from the worker,
    the jointed mesh keeps its bodies (A7: each body its own shell) — and so does the project's copy of the design,
    re-checked by `slice_sections` with 0 FAIL, the optimizer never run again."""
    from ajslice.gui import design as D
    from ajslice.io.stl import load_mesh
    # 2026-11-13 (separate, not articulated): on SYNTH_pin_hinge (the original holds 2 of 2); SYNTH_link_pair's
    # original holds neither part, so it is one design of separate parts, not a pair (was SYNTH_link_pair)
    link = ROOT / "fixtures" / "optimizer" / "synthetic" / "SYNTH_pin_hinge.stl"
    job = WK.start(load_mesh(link), mushroom_profile(), dict(intent="preserve", target_height_mm=0.5, max_width_mm=8.0,
                                                             allow_removal=False), "SYNTH_pin_hinge")
    assert job.wait(900) and job.status == "done", (job.status, job.error, job.log_tail())
    raw = job.result["raw"]
    assert all(n == 0 for n in job.result["fail_layers"])
    j, sb = D.articulated_pair(list(raw))
    assert j is not None and sb is not None, [c.name for c in raw]
    assert int(j.mesh.metadata.get("bodies") or 0) >= 2
    meta, members = PRJ.encode_design(j)
    back = PRJ.decode_design(meta, members)
    import numpy as np
    assert np.array_equal(back.mesh.vertices, j.mesh.vertices) and np.array_equal(back.mesh.faces, j.mesh.faces)
    assert back.mesh.metadata.get("bodies") == j.mesh.metadata.get("bodies")
    assert len(back.stack.sections) == len(j.stack.sections) and D.design_label(back) == D.design_label(j)
    res, notes = PRJ.reslice_design(back, meta)
    assert not notes and res.plan.n_layers == j.result.plan.n_layers
    assert res.plan.predicted_features() == j.result.plan.predicted_features()
    assert H.status_counts(H.layer_status_for(res)["statuses"]).get("fail", 0) == 0


# --------------------------------------------------------------------------- #
# D1 — undo / redo
# --------------------------------------------------------------------------- #
def test_undo_redo_each_command_type(win):
    st = win.undo.stack
    # profile / settings: a value, then the preset
    f = win.settings._rows["critical_angle_deg"].field
    user_edit(win, f, "45")
    assert f.value() == 45.0 and win.a_undo.text() == "Undo Critical angle 40 → 45"
    win.do_undo()
    assert f.value() == 40.0 and win.a_redo.text() == "Redo Critical angle 40 → 45"
    win.do_redo()
    assert f.value() == 45.0
    nz0 = win.settings.nozzle()
    win.settings.preset_combo.setFocus()
    pump(0.02)
    from PySide6.QtTest import QTest
    QTest.keyClick(win.settings.preset_combo, Qt.Key.Key_Down)          # a user's pick in the box (activated)
    pump(0.2)
    win.settings._combo_picked(win.settings.preset_combo.currentIndex())
    pump(0.1)
    nz1 = win.settings.nozzle()
    assert str(nz1) != str(nz0) and win.a_undo.text().startswith("Undo Preset")
    win.do_undo()
    assert str(win.settings.nozzle()) == str(nz0) and f.value() == 45.0      # the preset AND its values come back
    # a toggle
    box = win.settings._toggles["outline_only"].box
    user_click(win, box)
    assert box.isChecked() and "Outlines only" in win.a_undo.text()
    win.do_undo()
    assert not box.isChecked()
    # size
    load(win, BOWL)
    assert not st.can_undo()                                           # a new model: a new document for undo
    h = win.model_card.height
    user_edit(win, h, "1500")
    assert h.value() == 1500.0 and ("Height" in win.a_undo.text() or "Size" in win.a_undo.text())
    win.do_undo()
    assert h.value() != 1500.0
    win.do_redo()
    assert h.value() == 1500.0 and win.model_card.size_src == "height"
    # the parametric card, then a lattice parameter
    win.set_source("param")
    d = win.struct_card.pad_d
    user_edit(win, d, "6")
    assert d.value() == 6.0 and win.a_undo.text() == "Undo Diameter 4 → 6"
    win.do_undo()
    assert d.value() == 4.0 and win.struct_card.params()["name"].startswith("Pad_2D_4mm")
    win.struct_card.kind.set_current("lattice", emit=True)
    pump(0.1)
    win.undo.rebase()
    page = win.struct_card.lattice
    n0 = next(n for n, fl in page.form().fields.items() if hasattr(fl, "value") and n.startswith("n"))
    fld = page.form().fields[n0]
    v0 = fld.value()
    user_edit(win, fld, str(int(v0 or 3) + 1))
    assert fld.value() == int(v0 or 3) + 1 and win.a_undo.text().startswith("Undo Lattice")
    win.do_undo()
    assert page.form().fields[n0].value() == v0


def test_typing_in_one_field_is_one_step(win):
    f = win.settings._rows["clearance_um"].field
    n0 = len(win.undo.stack.done)
    user_edit(win, f, "123")                                           # 1 → 12 → 123: three edits, ONE step
    assert f.value() == 123.0
    assert len(win.undo.stack.done) == n0 + 1 and win.a_undo.text() == "Undo Clearance 60 → 123"
    time.sleep(U.COALESCE_S + 0.1)
    user_edit(win, f, "90")                                            # later: a new step
    assert len(win.undo.stack.done) == n0 + 2
    from PySide6.QtTest import QTest
    QTest.keyClick(f, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)   # Ctrl+Z in the field: the app's undo
    pump(0.1)
    assert f.value() == 123.0
    QTest.keyClick(f, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    pump(0.1)
    assert f.value() == 60.0
    QTest.keyClick(f, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)   # Ctrl+Y redo
    pump(0.1)
    assert f.value() == 123.0


def test_undo_use_this_design_brings_the_original_back_without_the_optimizer(win, monkeypatch):
    sliced_mushroom(win)
    original_model, original_ps = win.model, win.ps
    sh, cand = use_first(win)
    assert win.model.candidate is cand and win.unsaved_design() is not None
    assert win.a_undo.text().startswith("Undo Use this design")
    import importlib
    C = importlib.import_module("ajslice.optimize.candidates")
    monkeypatch.setattr(C, "optimize", lambda *a, **k: (_ for _ in ()).throw(AssertionError("optimizer called")))
    win.do_undo()
    pump(0.3)
    assert win.model is original_model and win.ps is original_ps and win.unsaved_design() is None
    win.do_redo()
    pump(0.3)
    assert win.model.candidate is cand and win.ps.optimized["candidate"] is cand
    win.back_to_original()                                             # the menu's own way back (an undo step too)
    pump(0.3)
    assert win.model is original_model and win.a_undo.text() == "Undo Back to the original"
    win.do_undo()
    assert win.model.candidate is cand
    assert not mp.active_children()


# --------------------------------------------------------------------------- #
# D1 — project files
# --------------------------------------------------------------------------- #
def _set_state(win):
    """A profile, settings and card values that differ from the defaults."""
    win.settings.set_values({"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 42.0,
                             "clearance_um": 75.0})
    win.settings.confirm.setChecked(True)
    win.settings._toggles["outline_only"].box.setChecked(True)
    win.settings._segs["edge"].seg.set_current("inset", emit=True)
    win.settings.set_ink({"dried_density_g_cm3": 1.2, "solids_fraction": 0.4, "name": "LFP-synth"})
    win.struct_card.pad_d.setValue(5.0)
    win.struct_card.wavy_ys.setValue(0.75)
    win.struct_card.kind.set_current("wavy")
    win.struct_card._kind_picked("wavy")
    pump(0.2)


def test_project_round_trip_profile_settings_card_and_the_unsaved_design(win, tmp_path, monkeypatch):
    _set_state(win)
    sliced_mushroom(win)
    sh, cand = use_first(win)
    win._g3_notes = "synthetic mushroom, test notes"
    ref_settings = U.settings_state(win.settings)
    ref_card = U.card_state(win.struct_card)
    plan = win.ps.plan
    p = tmp_path / "proj" / "mushroom.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as() and p.is_file()
    # v1.3 fix round (2026-11-07): unsaved is "*" (was "•"). Was: … and "•" not in win.windowTitle()
    assert win.windowTitle().startswith("mushroom.ajslice — ") and "*" not in win.windowTitle()
    names = zipfile.ZipFile(p).namelist()
    assert {"project.json", "design/stack.json", "design/sections.npz", "design/mesh.npz", "design/plan.json",
            "design/record.json", "design/candidate.json"} <= set(names)
    assert not any(n.startswith("model/") for n in names)              # not embedded by default
    data = json.loads(zipfile.ZipFile(p).read("project.json"))
    assert data["format"] == PRJ.FORMAT and data["format_version"] == PRJ.FORMAT_VERSION
    assert data["model"]["sha256"] == H.sha256_bytes(MUSHROOM.read_bytes())
    assert data["profile"]["provenance"]["critical_angle_deg"][0] == "user"
    assert data["design"]["unsaved"] is True and data["history"]
    # a fresh window opens it — the design comes back from the file, the optimizer is never called
    import importlib
    C = importlib.import_module("ajslice.optimize.candidates")
    monkeypatch.setattr(C, "optimize", lambda *a, **k: (_ for _ in ()).throw(AssertionError("optimizer called")))
    w2 = make_win(tmp_path, monkeypatch, "w2")
    try:
        w2.open_project(p)
        assert wait(lambda: w2.project_path == p, 120), w2.dialogs.asked
        settle(w2)
        assert U.settings_state(w2.settings) == ref_settings
        assert U.card_state(w2.struct_card) == ref_card
        ps = w2.unsaved_design()
        assert ps is not None and ps.optimized["unsaved"] and w2.model.candidate is not None
        c2 = w2.model.candidate
        assert c2.name == cand.name and ps.plan.name == plan.name
        assert ps.plan.n_layers == plan.n_layers and ps.plan.predicted_features() == plan.predicted_features()
        assert abs(c2.metrics.volume_ratio - cand.metrics.volume_ratio) < 1e-9
        assert len(c2.mesh.vertices) == len(cand.mesh.vertices)
        assert w2.model.origin is not None and w2.model.origin.sha == data["model"]["sha256"]
        assert w2._g3_notes == "synthetic mushroom, test notes"
        # v1.3 fix round (2026-11-07): unsaved is "*" (was "•")
        assert not w2.g3_dirty() and "*" not in w2.windowTitle() and "not saved" in w2.windowTitle()
        assert str(p) in w2._g3_recent()
        assert not w2.undo.stack.can_undo()
    finally:
        close_win(w2)


def test_missing_and_changed_model(win, tmp_path, monkeypatch):
    model = tmp_path / "models" / "tilt.stl"
    model.parent.mkdir(parents=True)
    model.write_bytes(TILT.read_bytes())
    load(win, model)
    p = tmp_path / "t.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    moved = tmp_path / "elsewhere" / "tilt.stl"
    moved.parent.mkdir()
    model.rename(moved)
    w2 = make_win(tmp_path, monkeypatch, "w2")
    try:
        # missing → asks to locate it; the located file opens
        w2.dialogs.answers = ["locate"]
        w2.dialogs.opens = [str(moved)]
        w2.open_project(p)
        assert wait(lambda: w2.project_path == p, 60)
        t, text, keys = w2.dialogs.asked[-1]
        assert t == "The model is missing" and keys[0] == "locate" and "tilt.stl" in text
        assert w2.model is not None and Path(w2.model.path) == moved
        # changed (another mesh in its place) → says so; Cancel keeps the window as it was
        moved.write_bytes(BOWL.read_bytes())
        w2.project_path = None
        before = w2.model
        w2.dialogs.answers = ["locate", "cancel"]
        w2.dialogs.opens = [str(moved)]
        w2.open_project(p)
        assert wait(lambda: any(a[0] == "The model changed" for a in w2.dialogs.asked), 30)
        pump(0.3)
        t, text, keys = w2.dialogs.asked[-1]
        assert t == "The model changed" and keys == ["new", "cancel"] and "SHA-256" in text
        assert w2.model is before and w2.project_path is None
        # … "Use the new file" opens with it
        w2.dialogs.answers = ["locate", "new"]
        w2.dialogs.opens = [str(moved)]
        w2.open_project(p)
        assert wait(lambda: w2.project_path == p, 60)
        assert w2.model.sha == H.sha256_bytes(BOWL.read_bytes())
    finally:
        close_win(w2)


def test_embedded_model_opens_without_the_file(win, tmp_path, monkeypatch):
    model = tmp_path / "m" / "bowl.stl"
    model.parent.mkdir()
    model.write_bytes(BOWL.read_bytes())
    load(win, model)
    win.a_proj_embed.trigger()
    p = tmp_path / "e.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    assert "model/bowl.stl" in zipfile.ZipFile(p).namelist()
    model.unlink()
    w2 = make_win(tmp_path, monkeypatch, "w2")
    try:
        w2.open_project(p)
        assert wait(lambda: w2.project_path == p, 60)
        assert not w2.dialogs.asked and w2.model is not None and w2.model.sha == H.sha256_bytes(BOWL.read_bytes())
    finally:
        close_win(w2)


def test_a_newer_format_is_refused_politely_and_an_older_one_loads(win, tmp_path):
    newer = tmp_path / "newer.ajslice"
    PRJ.write_project(newer, {"format": PRJ.FORMAT, "format_version": PRJ.FORMAT_VERSION + 1,
                              "app": {"ajslice": "9.9"}})
    with pytest.raises(PRJ.NewerFormat) as ei:
        PRJ.read_project(newer)
    assert "9.9" in str(ei.value) and "newer" in str(ei.value)
    win.open_project(newer)
    assert wait(lambda: any("9.9" in t.text.text() for t in win.toasts.toasts()), 20)
    assert win.project_path is None
    older = tmp_path / "older.ajslice"
    PRJ.write_project(older, {"format": PRJ.FORMAT, "format_version": 0, "settings": {}, "card": {}})
    assert PRJ.read_project(older).data["format_version"] == PRJ.FORMAT_VERSION
    bad = tmp_path / "bad.ajslice"
    bad.write_text("not a zip")
    with pytest.raises(PRJ.ProjectError):
        PRJ.read_project(bad)


def test_title_dirty_dot_and_one_question_on_close(win, tmp_path):
    sliced_mushroom(win)
    p = tmp_path / "d.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    # v1.3 fix round (2026-11-07): unsaved is "*" (was "•"). Was: startswith("d.ajslice • — ")
    assert win.windowTitle().startswith("d.ajslice — ") and "*" not in win.windowTitle()
    f = win.settings._rows["clearance_um"].field
    user_edit(win, f, "80")
    assert win.windowTitle().startswith("d.ajslice* — ")
    win.do_undo()                                                      # back to the saved state: clean again
    assert "*" not in win.windowTitle()
    win.do_redo()
    use_first(win)
    from PySide6.QtGui import QCloseEvent
    win.dialogs.asked.clear()
    win.dialogs.answers = ["cancel"]
    ev = QCloseEvent()
    win.closeEvent(ev)
    assert not ev.isAccepted() and len(win.dialogs.asked) == 1         # ONE question, not two in a row
    title, text, keys = win.dialogs.asked[0]
    assert keys == ["save", "export", "discard", "cancel"] and "not exported" in text
    win.dialogs.answers = ["save"]                                     # Save project keeps the design in the file
    ev = QCloseEvent()
    win.closeEvent(ev)
    assert ev.isAccepted() and json.loads(zipfile.ZipFile(p).read("project.json"))["design"]["unsaved"]


def test_recovery_file_written_offered_and_never_over_the_users_file(qapp, tmp_path, monkeypatch):
    """A session that crashes (a real process ended with os._exit) leaves its recovery file in the app's own folder;
    the next start offers it; the user's project file is never written by the autosave."""
    rec = tmp_path / "recovery"
    monkeypatch.setenv("AJSLICE_RECOVERY_DIR", str(rec))
    proj = tmp_path / "mine.ajslice"
    script = f"""
import os, sys, time
sys.path.insert(0, {str(ROOT)!r})
os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["AJSLICE_GUI_DEV_WORKSPACE"] = "1"
from PySide6.QtCore import QSettings, QCoreApplication
from PySide6.QtWidgets import QApplication
app = QApplication([])
from ajslice.gui.window import MainWindow, Prefs
w = MainWindow(theme="dark", prefs=Prefs(QSettings({str(tmp_path / 'crash.ini')!r}, QSettings.Format.IniFormat)))
class D:
    def save_path(self, *a): return {str(proj)!r}
    def ask(self, *a): return "discard"
w.dialogs = D()
w.settings.confirm.setChecked(True)
w.open_model({str(BOWL)!r})
t0 = time.monotonic()
while w.model is None and time.monotonic() - t0 < 60:
    app.processEvents(); time.sleep(0.01)
assert w.save_project_as()
w.settings.set_values({{"critical_angle_deg": 47.0}})
w._g3_mark_dirty("test edit")
p = w._g3_autosave(force=True)
print("RECOVERY", p, flush=True)
os._exit(1)
"""
    env = dict(os.environ, AJSLICE_RECOVERY_DIR=str(rec), PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=180)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RECOVERY")), "")
    assert line, out.stdout + out.stderr
    rpath = Path(line.split(" ", 1)[1])
    assert rpath.is_file() and rpath.parent == rec and proj.is_file()
    saved = proj.read_bytes()
    assert PRJ.read_project(rpath).data["recovery"]["project_path"] == str(proj)
    w = make_win(tmp_path, monkeypatch, "next")
    try:
        assert PRJ.recovery_dir(w.prefs) == rec
        w.dialogs.answers = ["recover"]
        assert w.check_recovery() == "recover"
        title, text, keys = w.dialogs.asked[-1]
        assert text.startswith("Recover the unsaved project from ") and keys == ["recover", "discard", "later"]
        assert wait(lambda: w.model is not None and w.project_path == proj, 60)
        settle(w)
        pump(0.6)
        assert w.settings._rows["critical_angle_deg"].field.value() == 47.0
        # v1.3 fix round (2026-11-07): unsaved is "*" (was "•"). Was: startswith("mine.ajslice • ")
        assert w.g3_dirty() and w.windowTitle().startswith("mine.ajslice* ")
        assert not rpath.exists()                                      # the crashed session's file was taken over
        w._g3_mark_dirty("more")
        mine = w._g3_autosave(force=True)
        assert mine is not None and mine.parent == rec and mine != proj
        assert proj.read_bytes() == saved                              # the autosave never writes the user's file
        # the project changed on disk since it was opened: Save asks; Cancel leaves it as it is
        proj.write_bytes(saved + b"")
        w._g3_file_sha = "something else"
        w.dialogs.answers = ["cancel"]
        assert not w.save_project() and proj.read_bytes() == saved
        assert w.dialogs.asked[-1][0] == "The project changed on disk"
    finally:
        close_win(w)
    assert not any(rec.glob("session-*.ajslice")), list(rec.iterdir())      # a clean exit leaves none


def test_save_as_writes_only_the_chosen_file(win, tmp_path):
    """Nothing is written until the user picks a file (Cancel writes nothing); the save is atomic (no temporary file
    left next to it); a name without the suffix gets .ajslice."""
    load(win, BOWL)
    win.dialogs.save_path = lambda *a: None
    assert not win.save_project_as() and win.project_path is None
    assert not list(tmp_path.rglob("*.ajslice")) and not list(tmp_path.rglob(".*.tmp-*"))
    win.dialogs = AskDialogs(tmp_path)
    win.dialogs.save_to = [str(tmp_path / "named")]
    assert win.save_project_as() and win.project_path == tmp_path / "named.ajslice"
    assert sorted(p.name for p in tmp_path.iterdir() if "named" in p.name) == ["named.ajslice"]


def test_a_dropped_project_opens(win, tmp_path, monkeypatch):
    load(win, BOWL)
    p = tmp_path / "drop.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    w2 = make_win(tmp_path, monkeypatch, "w2")
    try:
        w2._dropped(str(p))                                            # the workspace's drop
        assert wait(lambda: w2.project_path == p and w2.model is not None, 60)
    finally:
        close_win(w2)


def test_model_for_batch_gives_the_projects_model_file(win, tmp_path):
    """The batch runs a project through `model_for_batch(path, dest)`: the model's own file when unchanged, the
    embedded copy written into the batch's scratch folder, and a refusal for a changed / missing model without one."""
    from ajslice import batch as B
    assert B._project_support() is PRJ.model_for_batch
    model = tmp_path / "m" / "bowl.stl"
    model.parent.mkdir()
    model.write_bytes(BOWL.read_bytes())
    load(win, model)
    win.settings.set_values({"critical_angle_deg": 44.0})
    p = tmp_path / "b.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    got = PRJ.model_for_batch(p, tmp_path / "scratch")
    assert Path(got) == model and got.profile["values"]["critical_angle_deg"] == 44.0 and got.size["sha"]
    assert not (tmp_path / "scratch").exists()                         # nothing extracted: the file is there
    model.write_bytes(TILT.read_bytes())                               # changed, no embedded copy → refused
    with pytest.raises(PRJ.ProjectError, match="changed"):
        PRJ.model_for_batch(p, tmp_path / "scratch")
    model.write_bytes(BOWL.read_bytes())
    win.a_proj_embed.trigger()
    assert win.save_project()
    model.unlink()                                                     # missing → the embedded copy, in the scratch
    got = PRJ.model_for_batch(p, tmp_path / "scratch")
    assert Path(got).parent == tmp_path / "scratch" and Path(got).read_bytes() == BOWL.read_bytes()
    B2 = PRJ.model_for_batch(p, tmp_path / "scratch")                  # never over a file already there
    assert Path(B2) != Path(got)


def test_a_file_given_at_start_opens(win, tmp_path, monkeypatch):
    """`python -m ajslice.gui <file>` (a double-click on an .ajslice — the installer passes "%1"): the project opens;
    a mesh opens as a model; the recovery question comes first."""
    from ajslice.gui import app as A
    assert A.parse_args(["x.ajslice"]).path == "x.ajslice" and A.parse_args([]).path is None
    load(win, BOWL)
    p = tmp_path / "start.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    w2 = make_win(tmp_path, monkeypatch, "w2")
    try:
        assert A.open_at_start(w2, str(p)) == "project"
        assert wait(lambda: w2.project_path == p and w2.model is not None, 60)
    finally:
        close_win(w2)
    w3 = make_win(tmp_path, monkeypatch, "w3")
    try:
        assert A.open_at_start(w3, str(TILT)) == "model"
        assert wait(lambda: w3.model is not None and w3.model.disp == TILT.name, 60)
        assert A.open_at_start(w3, str(tmp_path / "nope.stl")) is None
    finally:
        close_win(w3)


# --------------------------------------------------------------------------- #
# D7 — diagnostics
# --------------------------------------------------------------------------- #
def test_diagnostics_zip_lists_files_without_geometry_and_redacts_home(win, tmp_path, monkeypatch):
    from ajslice.gui import diagnostics as DG
    home = tmp_path / "home" / "user"
    model = home / "models" / "bowl.stl"
    model.parent.mkdir(parents=True)
    model.write_bytes(BOWL.read_bytes())
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    load(win, model)
    slice_and_wait(win)
    win.open_diagnostics()
    sh = win._g3_diag_sheet
    assert sh.isVisible() and not sh.include.isChecked()
    names = [n for n, _ in sh.parts]
    assert {"README.txt", "versions.json", "opengl.json", "settings.json", "last_plan_summary.json"} <= set(names)
    assert not any(n.startswith("model/") or n == "plan.json" for n in names)
    from PySide6.QtWidgets import QLabel
    shown = [w.text() for w in sh.findChildren(QLabel) if w.isVisibleTo(sh)]
    assert all(n in shown for n in names) and any("KB" in t or " B" in t for t in shown)   # the list + sizes first
    blob = b"".join(b for _, b in sh.parts)
    assert str(home).encode() not in blob, [n for n, b in sh.parts if str(home).encode() in b]
    assert b"~/models/bowl.stl" in dict(sh.parts)["settings.json"]          # the model's path, as ~
    summ = json.loads(dict(sh.parts)["last_plan_summary.json"])

    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)
    assert not (set(keys(summ)) & DG.GEOM_KEYS)
    vers = json.loads(dict(sh.parts)["versions.json"])
    assert vers["ajslice"] and vers["Qt"] and vers["numpy"] and "sha256" in vers["preset_table"]
    out = tmp_path / "diag"
    win.dialogs.folder_path = out
    p = sh.save_zip()
    assert p is not None and p.parent == out and sorted(zipfile.ZipFile(p).namelist()) == sorted(names)
    p2 = DG.write_zip(out, sh.parts, stem=p.stem)                      # never over an existing zip
    assert p2 != p and p.is_file()
    win.open_diagnostics()
    sh.include.setChecked(True)
    names2 = [n for n, _ in sh.parts]
    assert "model/bowl.stl" in names2 and "plan.json" in names2
    assert dict(sh.parts)["model/bowl.stl"] == BOWL.read_bytes()


def test_diagnostics_has_the_last_optimizer_run(win):
    from ajslice.gui import diagnostics as DG
    sliced_mushroom(win)
    sh = run_sheet(win, hook="exit9")
    finish(sh, 60)
    d = json.loads(dict(DG.collect(win))["last_optimizer_run.json"])
    assert d["status"] == "crashed" and d["exit_code"] == 9 and d["log_tail"]
    sh = run_sheet(win)
    finish(sh)
    d = json.loads(dict(DG.collect(win))["last_optimizer_run.json"])
    assert d["status"] == "done" and d["candidates"] and all("fail_layers" in c for c in d["candidates"])
    assert not any(k in json.dumps(d) for k in ('"vertices"', '"sections"'))


def test_g3_demos_exist():
    from ajslice.gui.demo import DEMOS
    for k in ("project_title", "edit_menu", "recovery", "opt_running", "opt_cancelled", "opt_crashed",
              "diagnostics"):
        assert k in DEMOS
