"""1.9: what the app says when a count, a search or a run could not be finished, and its plain words.

* A design whose FAIL layers could not be counted is never shown as printing: it is held back, and the sheet says its
  count could not be made (never "0 failing layers").
* *Cancel* of a run whose model's holes, bores and rooms could not be found: the app says why no design could be
  checked, as the command line's stop does (the worker sends the sentence as soon as it is known).
* The plain panel's clearance "Limit" is the clearance the checks use, c(n) with its layer count.
* The Export sheet shows no command line (rule U-1): the multi-material job's command is only behind the
  Multi-material sheet's *Copy CLI*.

Geometry: synthetic fixtures (SYNTH_mushroom, SYNTH_parts_apart) and code-built plans; presets 300 and 300-LFP."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import re
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from .test_gui_app import qapp  # noqa: E402,F401
from .test_v11_g3 import close_win, finish, make_win, pump, run_sheet, sliced_mushroom, wait  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
APART = REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_parts_apart.stl"
PRESETS = ("300", "300-LFP")


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from ajslice.ui import jobs as J
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    w = make_win(tmp_path, monkeypatch)
    yield w
    close_win(w)


def _fake(name):
    return types.SimpleNamespace(name=name, metrics=None, result=None, ops=[], stack=types.SimpleNamespace(meta={}))


def _blob(sh):
    from PySide6.QtWidgets import QLabel
    labels = {id(w): w for w in sh.empty.findChildren(QLabel)}
    for lay in (sh.empty_lines, sh.crash_lines):
        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if w is not None:
                labels[id(w)] = w
    return " ".join(w.text() for w in labels.values() if w.text().strip())


# --------------------------------------------------------------------------------------------- a FAIL count
def test_a_design_not_counted_is_held_back_and_said(win):
    from ajslice.gui.optimizer import NoCandidate, OptimizerSheet, Shown, _missing_reason
    stub = types.SimpleNamespace(_run_prm={}, params=lambda: {})
    a, b = _fake("A"), _fake("B")
    got = OptimizerSheet._wrap(stub, {"raw": [a, b], "fail_layers": [0, None], "env_reasons": None})
    assert isinstance(got, Shown) and list(got) == [a]
    assert got.held == [{"kind": None, "name": "B", "label": "", "fail_layers": None}]
    assert _missing_reason("solid", [dict(got.held[0], kind="solid")], None) == (
        "Not shown: its failing layers could not be counted — an optimized design is shown only when none of its "
        "layers fail.")
    nc = OptimizerSheet._wrap(stub, {"raw": [a, b], "fail_layers": [None, 2], "env_reasons": None})
    assert isinstance(nc, NoCandidate) and nc.dropped == ["B"] and nc.uncounted == ["A"]
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    sh._slice_reasons = []                             # no reason of the slice to show: the held designs decide
    sh.show_no_candidate(NoCandidate(None, sh.params(), uncounted=["A"]))
    txt = _blob(sh)
    assert "The failing layers of 1 design could not be counted, so it is not shown." in txt
    assert "there is nothing to redesign" not in txt and sh.empty._title.text() == "No redesign prints at this size"


# --------------------------------------------------------------------------------------------- a cancel
SENTENCE = ("The element check (holes, bores, rooms kept) could not be completed: finding the model's holes, bores and "
            "rooms failed with an error (RuntimeError: SYNTH test). This is a defect of the program, not a finding "
            "about the model: no design could be checked for keeping them, so none is offered.")


def test_a_cancel_says_why_no_design_could_be_checked(win):
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    got = []
    sh.runFinished.connect(lambda sev, line: got.append((sev, line)))
    sh._finish(types.SimpleNamespace(status="cancelled", note="", early=None, in_process=False,
                                     elements_unchecked=SENTENCE))
    pump(0.1)
    assert sh.error._text.text() == "Cancelled — no design could be checked (a defect of the program); nothing was saved."
    assert "finding the model's holes, bores and rooms failed with an error (RuntimeError: SYNTH test)" in _blob(sh)
    assert got[-1][0] == "fail" and "no design could be checked" in got[-1][1]
    sh._finish(types.SimpleNamespace(status="cancelled", note="", early=None, in_process=False,
                                     elements_unchecked=""))
    pump(0.1)                                          # a plain cancel: as before
    assert "nothing was saved or shown" in sh.error._text.text() and "SYNTH test" not in _blob(sh)


@pytest.mark.slow
def test_a_real_worker_sends_the_sentence_before_the_cancel(win):
    """A real worker (test hook "unchecked-hang": it sends the run's sentence, then keeps running): the job keeps the
    sentence; Cancel ends the process and the sheet says it."""
    sliced_mushroom(win)
    sh = run_sheet(win, hook="unchecked-hang")
    job = sh.job
    assert wait(lambda: bool(getattr(job, "elements_unchecked", "")) or not job.running, 120)
    assert job.running and job.elements_unchecked.startswith("test: the model's holes, bores and rooms could not be")
    sh.cancel.click()
    assert job.wait(60)
    finish(sh, 60)
    assert job.status == "cancelled" and job.early is None
    assert sh.error._text.text().startswith("Cancelled — no design could be checked")
    assert "test: the model's holes, bores and rooms could not be found" in _blob(sh)


# --------------------------------------------------------------------------------------------- the clearance limit
@pytest.mark.parametrize("preset", PRESETS)
def test_the_plain_panel_limit_is_the_clearance_of_the_flags(preset):
    from ajslice import pipeline as PL
    from ajslice.baseline import _profile
    from ajslice.gui import adapters as A
    from ajslice.services import helpers as H
    res = PL.slice_stl(str(APART), _profile(preset), workers=1)
    st = H.layer_status_for(res)
    lines = A.plain_lines(res.plan, H.minimal_summary(res.plan), st["statuses"], st["ranges"])
    line = next(ln for ln in lines if ln.code == "CLEARANCE")
    limit = dict(line.rationale.rows)["Limit"]
    fl = next(f for f in res.plan.flags if f.code == "CLEARANCE" and f.severity.value == "warn")
    used = re.search(r"< (\d+) µm", fl.message).group(1)
    n = res.plan.n_layers
    assert limit == (f"{used} µm clearance (at {n} layers)" if preset == "300-LFP" else "60 µm clearance"), limit


# --------------------------------------------------------------------------------------------- the Export sheet
COMMAND = re.compile(r"(?<![\w-])--[a-z]|\bCLI:|\bCLI's\b|\bajslice\s+(?:multi|slice|optimize|gen|batch)\b|"
                     r"ajslice\.plan/")


def test_the_export_sheet_shows_no_command_line(qapp, tmp_path):
    """Every text and tooltip of the Export sheet (the files, the multi-material note, the buttons): no command line,
    no command-line flag, no "CLI:" — the command is only behind the Multi-material sheet's Copy CLI."""
    import time
    from PySide6.QtWidgets import QApplication, QWidget
    from ajslice.generators import pillar_grid
    from ajslice.gui.export import ExportSheet
    from ajslice.gui.tasks import Background
    from ajslice.model import ProcessProfile
    from ajslice.ui import _helpers as H
    prof = ProcessProfile.from_nozzle("300-LFP", arc_diameter_um=30, layer_height_um=2.0, critical_angle_deg=55)
    plan = pillar_grid(prof, layers=20, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 60], name="SYNTH_grid")
    host = QWidget()
    bg = Background(host)
    sh = ExportSheet(host, plan=plan, summary=H.minimal_summary(plan), statuses=[], key="k", bg=bg,
                     save_bytes=lambda *a, **k: None, save_folder=lambda *a, **k: None, pick_folder=lambda *a: None,
                     toast=lambda *a, **k: None, last_frames_dir=str(tmp_path))
    t0 = time.time()
    while sh.bundle is None and time.time() - t0 < 120:
        QApplication.processEvents()
        time.sleep(0.02)
    texts = []
    for w in [sh] + sh.findChildren(QWidget):
        for get in ("text", "toolTip", "placeholderText", "title"):
            fn = getattr(w, get, None)
            if callable(fn):
                try:
                    t = fn()
                except TypeError:
                    continue
                if isinstance(t, str) and t.strip():
                    texts.append(t)
    assert any("Multi-material" in t for t in texts) and any("Summary .json" in t for t in texts)
    bad = [t for t in texts if COMMAND.search(t)]
    assert not bad, bad
    bg.wait_idle(120)
    bg.shutdown()
