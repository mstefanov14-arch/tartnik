"""1.8 wave 3 (package E5b): when finding the model's design elements (holes, bores, rooms) raises, no design is offered
(E5's rule: none could be checked for keeping them), and the run says so once in plain words — the command line's
"no candidate" line and summary, and the app's line and empty page. The run's own result is pinned in
`test_v18_work_budget.py::test_a_route_that_raises_is_listed_and_counted`.

Every model here is synthetic (`fixtures/synthetic_v160/SYNTH_v160_tee.stl`, 110 µm). Every check runs at preset 300
and at preset 300-LFP (rules: nothing tuned to one ink)."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from ajslice.baseline import _profile
from ajslice.io.stl import load_mesh
from ajslice.optimize import candidates as C
from ajslice.optimize import elements as EL

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
PRESETS = ("300", "300-LFP")
HEAD = ("The element check (holes, bores, rooms kept) could not be completed: finding the model's holes, bores and "
        "rooms failed with an error (RuntimeError: SYNTH test: on purpose). This is a defect of the program, not a "
        "finding about the model: no design could be checked for keeping them, so none is offered.")


def _boom(*a, **k):
    raise RuntimeError("SYNTH test: on purpose")


@pytest.fixture
def no_elements(monkeypatch):
    monkeypatch.setattr(EL, "find_elements", _boom)
    C._DIAG_CACHE.clear()
    yield
    C._DIAG_CACHE.clear()


def test_the_run_sentence_names_the_error_and_reads_as_no_budget():
    """The sentence itself (no run): the error's name and first line, and no word a budget reader matches."""
    txt = C._elements_unchecked_text(RuntimeError("SYNTH first line\nsecond line"))
    assert txt == HEAD.replace("SYNTH test: on purpose", "SYNTH first line")
    assert "stopped" not in txt and "not tried" not in txt and "stopped" not in C.ELEMENTS_UNCHECKED_DESIGN


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_command_line_says_it_once(preset, no_elements, tmp_path, capsys):
    from ajslice import cli
    out = tmp_path / "o"
    typed = ["--crit", "40", "--layer", "2", "--droplet", "30"] if preset == "300" else []   # (300-LFP: its own)
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", "--preset", preset, *typed,
                   "--out", str(out)])
    err = capsys.readouterr().err
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["candidates"] == [] and summ["why"].startswith(HEAD + " Not offered for that reason: ")
    assert summ["notes"][0] == summ["why"] and summ["suggestions"] == []
    assert [r["route"] for r in summ["failed_routes"]] == ["finding the design elements (holes, bores, rooms)"]
    assert ("no candidate: " + summ["why"]) in err
    assert "note: 1 design route failed: finding the design elements (holes, bores, rooms) (RuntimeError: SYNTH test: " \
           "on purpose) — a defect of the program, not a reason about the design" in err
    assert err.count("could not be completed") == 1, err                 # one sentence, not one per design
    assert "budget" not in err
    assert rc == 1                                                         # the original does not print as it is


# --------------------------------------------------------------------------------------------- the app
pytest.importorskip("PySide6")
from .test_v11_g3 import close_win, make_win, sliced_mushroom  # noqa: E402
from .test_gui_app import qapp  # noqa: E402,F401


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from ajslice.ui import jobs as J
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    w = make_win(tmp_path, monkeypatch)
    yield w
    close_win(w)


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_app_says_it_once(preset, no_elements, win):
    """The run's real result handed to the sheet as a finished job: the line it sends says a defect of the program, the
    empty page's title says no design could be checked, and the sentence is on the page once."""
    from PySide6.QtWidgets import QLabel
    res = C.optimize(load_mesh(TEE), _profile(preset), intent="preserve", target_height_mm=0.11, max_width_mm=8.0)
    assert len(res) == 0 and res.elements_unchecked
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    got = []
    sh.runFinished.connect(lambda sev, line: got.append((sev, line)))
    job = types.SimpleNamespace(status="done", note="", result={"raw": res, "fail_layers": [], "env_reasons": None})
    sh._finish(job)
    assert got, "the sheet sent no line"
    sev, line = got[-1]
    assert sev == "fail" and line.startswith(
        "The optimizer finished — no design could be checked for the model's holes, bores and rooms, a defect of the "
        "program (Optimize for AJ… says which error). 1 design route failed: finding the design elements"), line
    assert sh.empty._title.text() == "No design could be checked (a defect of the program)"
    labels = {id(w): w for w in sh.empty.findChildren(QLabel)}          # (each label once: the page's lines are
    for i in range(sh.empty_lines.count()):                              #  children of the banner too)
        w = sh.empty_lines.itemAt(i).widget()
        if w is not None:
            labels[id(w)] = w
    blob = " ".join(w.text() for w in labels.values() if w.text().strip())
    assert blob.count("could not be completed") == 1, blob
    assert "finding the model's holes, bores and rooms failed with an error" in blob.lower()   # (the page's
    assert "not offered for that reason: hollow support" in blob.lower()                       #  bullets start
    assert "time" not in sh.empty._title.text().lower()                                        #  capitalised)


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_each_design_is_listed_once(preset, no_elements):
    """2026-12-03 (E5c): two chains are both called "Low-poly body" (each lost to the same defect): the run's list
    names it once, and every design not offered for that reason is in it."""
    res = C.optimize(load_mesh(TEE), _profile(preset), intent="preserve", target_height_mm=0.11, max_width_mm=8.0)
    defects = [s["chain"] for s in res.skipped if s["reason"] == "defect"]
    assert defects.count("Low-poly body") == 2, defects                  # (the case this test is for)
    listed = res.why.split("Not offered for that reason: ", 1)[1].rstrip(".").split(", ")
    assert listed == list(dict.fromkeys(defects)) and listed.count("Low-poly body") == 1, listed
