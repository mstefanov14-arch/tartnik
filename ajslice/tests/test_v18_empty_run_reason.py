"""1.8 wave 3 (package E5c): the reason an empty optimizer run gives is decided from facts the run holds — a check that
could not be completed (a defect of the program), a budget that bound, a user's stop — never from words read out of a
sentence. Before, a check that raised in every design's slice was reported as "No redesign finished within the time /
memory budget", because E5's sentence says "the program stopped with an error" and the reason matched "stopped".

The original is checked normally; the check raises in the designs' slices only (armed once the original is
diagnosed). Every model is synthetic (`fixtures/synthetic_v160/SYNTH_v160_tee.stl`, 110 µm); every check runs at
preset 300 and at preset 300-LFP. Events, not times: the budget case runs under budget="work"."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from ajslice.baseline import _profile
from ajslice.io.stl import load_mesh
from ajslice.optimize import candidates as C
from ajslice.progress import CancelToken, Cancelled

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
PRESETS = ("300", "300-LFP")
ERR = "RuntimeError: SYNTH test: on purpose"
CHECKS = {"support": "support check", "gap": "gap check of the widened features"}


def _arm(monkeypatch, check: str, first_only: bool = False) -> list:
    """The check raises in the designs' slices (all, or only the first design's): armed once the original is
    diagnosed. Returns the counter of raises."""
    import ajslice.slicer.support as SUP
    import ajslice.slicer.widen as WD
    mod, name = {"support": (SUP, "check_support"), "gap": (WD, "check_gaps")}[check]
    real = getattr(mod, name)
    state = {"armed": False}
    raised = []

    def maybe(*a, **k):
        if state["armed"] and not (first_only and raised):
            raised.append(1)
            raise RuntimeError("SYNTH test: on purpose")
        return real(*a, **k)
    monkeypatch.setattr(mod, name, maybe)
    rd = C.diagnose

    def diag(*a, **k):
        out = rd(*a, **k)
        state["armed"] = True
        return out
    monkeypatch.setattr(C, "diagnose", diag)
    C._DIAG_CACHE.clear()
    return raised


def _run(preset: str, **kw):
    try:
        return C.optimize(load_mesh(TEE), _profile(preset), intent="preserve", target_height_mm=0.11,
                          max_width_mm=8.0, **kw)
    finally:
        C._DIAG_CACHE.clear()


def _names(res) -> list:
    return list(dict.fromkeys(s["chain"] for s in res.skipped if s["reason"] == "defect"))


# --------------------------------------------------------------------------------------------- the sentence
def test_the_defect_sentence_names_the_checks_the_error_and_each_design_once():
    d = [{"chain": "A", "check": "support check", "error": ERR}, {"chain": "B", "check": "support check", "error": ERR},
         {"chain": "B", "check": "gap check of the widened features", "error": "ValueError: other"}]
    assert C.check_defect_sentence(d, all_lost=True) == (
        "The support check and the gap check of the widened features could not be completed on any design, a defect "
        "of the program, so no design is offered. Not offered for that reason: A, B. The error: "
        f"{ERR}. This is not a finding about the model.")
    assert C.check_defect_sentence(d[:1], all_lost=False) == (
        "The support check could not be completed on 1 design, a defect of the program: it is not offered (A). The "
        f"error: {ERR}. This is not a finding about the model.")
    assert C.check_defect_sentence([], all_lost=True) == ""


def test_the_reason_is_chosen_from_facts_not_words():
    """A note that says "stopped" (a defect's own sentence) is no budget stop; a skipped record of a budget stop is."""
    defect_note = ("Hollow support: not offered — the support check could not be completed: the program stopped with "
                   "an error (RuntimeError: x).")
    why, _ = C.no_candidate_reason(None, {"fail_layers": 3}, [], [defect_note], "preserve", False)
    assert "budget" not in why
    why2, _ = C.no_candidate_reason(None, {"fail_layers": 3}, [], [], "preserve", False,
                                    stopped=[{"chain": "x", "reason": "run_time"}])
    assert why2.startswith("No redesign finished within the time / memory budget at this size.")
    assert C._reason_key([], [defect_note]) == ""
    assert C._reason_key([], [], stopped=[{"reason": "time"}]) == "every redesign was stopped by the time / memory budget"


# --------------------------------------------------------------------------------------------- the run
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("check", sorted(CHECKS))
def test_a_check_that_raises_in_every_design_is_said_as_a_defect(check, preset, monkeypatch):
    raised = _arm(monkeypatch, check)
    res = _run(preset)
    assert raised and len(res) == 0
    names = _names(res)
    assert names and len(names) == len(set(names))
    assert res.defects_only and {d["check"] for d in res.check_defects} == {CHECKS[check]}
    assert res.why == res.notes[0] == C.check_defect_sentence(res.check_defects, all_lost=True)
    assert res.why.startswith(f"The {CHECKS[check]} could not be completed on any design, a defect of the program")
    assert ("Not offered for that reason: " + ", ".join(names) + f". The error: {ERR}.") in res.why
    assert "budget" not in res.why and res.suggestions == []
    assert sum("could not be completed" in n for n in res.notes) == 1             # said once
    assert res.failed_routes == [{"route": CHECKS[check], "why": ERR}]           # one route per check
    assert all(s["text"] == f"{s['chain']}: not offered — its {CHECKS[check]} could not be completed (a defect of "
               "the program)" for s in res.skipped if s["reason"] == "defect")
    assert res.outcome["reason"] == "no design could be checked (a defect of the program)"


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_designs_offered_and_one_lost_to_a_defect_says_it_once(preset, monkeypatch):
    raised = _arm(monkeypatch, "support", first_only=True)
    res = _run(preset)
    assert len(raised) == 1 and len(res) > 0
    assert len(res.check_defects) == 1 and not res.defects_only
    assert res.notes[0] == C.check_defect_sentence(res.check_defects, all_lost=False)
    assert res.notes[0].startswith("The support check could not be completed on 1 design, a defect of the program")
    assert sum("could not be completed" in n for n in res.notes) == 1
    assert res.failed_routes == [{"route": "support check", "why": ERR}] and res.why == ""


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_one_lost_to_a_defect_the_rest_to_failing_layers_says_both_once(preset, monkeypatch):
    """Mixed: the first design's support check raises; every other design is taken for one with failing layers
    (`_prints` False, a fact): the run says the defect once and the other reason once."""
    raised = _arm(monkeypatch, "support", first_only=True)
    monkeypatch.setattr(C, "_prints", lambda c: False)
    res = _run(preset)
    assert len(raised) == 1 and len(res) == 0 and not res.defects_only
    head = C.check_defect_sentence(res.check_defects, all_lost=False)
    assert res.why.startswith(head + " ") and len(res.why) > len(head) + 1
    assert res.why.count("could not be completed") == 1 and "budget" not in res.why
    fails = [s for s in res.skipped if s["reason"] == "fails"]
    assert fails, res.skipped                                                     # the other reason, as records
    assert sum("could not be completed" in n for n in res.notes) == 1


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_a_work_budget_that_binds_keeps_todays_text(preset):
    """Every chain stopped by a work budget (0.001 s of work: machine-independent): the text is today's (taken from
    v18-w3 = 8935a90, scratch/e5b/c/budget_w3.json) and nothing says a defect."""
    res = _run(preset, budget="work", chain_budget_s=0.001)
    assert len(res) == 0 and not res.check_defects and not res.defects_only
    assert res.why == TODAY_WHY[preset], res.why
    assert len(res.skipped) == 8 and all(s["reason"] == "time" for s in res.skipped), res.skipped
    assert res.outcome["reason"] == "every redesign was stopped by the time / memory budget"


#: the empty run's sentence at v18-w3 (8935a90) for the run above (ours, the same at both presets)
TODAY_WHY = dict.fromkeys(PRESETS, ("No redesign finished within the time budget at this size: 8 redesigns were "
                                    "stopped by the work budget (0.001 s of work at the reference speed). What could "
                                    "work: running it without the time limit (the \"Run it without the time limit\" "
                                    "button)."))


# --------------------------------------------------------------------------------------------- a user's stop
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_a_stop_when_the_elements_could_not_be_found_says_so(preset, monkeypatch):
    """No design can be scored when the elements could not be found (none is offered as keeping them), so a user's
    stop always comes before any design: it raises, and says why none could be scored."""
    from ajslice.optimize import elements as EL
    tok = CancelToken()

    def boom(*a, **k):
        tok.cancel()                                   # the user stops the run right after
        raise RuntimeError("SYNTH test: on purpose")
    monkeypatch.setattr(EL, "find_elements", boom)
    C._DIAG_CACHE.clear()
    with pytest.raises(Cancelled) as ei:
        _run(preset, cancel=tok, on_design=lambda c, i: None)
    assert str(getattr(ei.value, "elements_unchecked", "")).startswith(
        "The element check (holes, bores, rooms kept) could not be completed: finding the model's holes, bores and "
        f"rooms failed with an error ({ERR}).")


# --------------------------------------------------------------------------------------------- the command line
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_command_line_says_the_defect_and_exits_1(preset, monkeypatch, tmp_path, capsys):
    from ajslice import cli
    _arm(monkeypatch, "support")
    out = tmp_path / "o"
    typed = ["--crit", "40", "--layer", "2", "--droplet", "30"] if preset == "300" else []
    rc = cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", "--preset", preset, *typed,
                   "--out", str(out)])
    C._DIAG_CACHE.clear()
    err = capsys.readouterr().err
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert rc == 1 and summ["candidates"] == []
    assert summ["why"].startswith("The support check could not be completed on any design, a defect of the program")
    assert ("no candidate: " + summ["why"]) in err
    assert f"note: 1 design route failed: support check ({ERR}) — a defect of the program" in err
    assert err.count("could not be completed") == 1 and "budget" not in err, err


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


def _finish(win, res):
    from PySide6.QtWidgets import QLabel
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    got = []
    sh.runFinished.connect(lambda sev, line: got.append((sev, line)))
    sh._finish(types.SimpleNamespace(status="done", note="", result={"raw": res, "fail_layers": [], "env_reasons": None}))
    labels = {id(w): w for w in sh.empty.findChildren(QLabel)}
    for i in range(sh.empty_lines.count()):
        w = sh.empty_lines.itemAt(i).widget()
        if w is not None:
            labels[id(w)] = w
    return sh, got[-1], " ".join(w.text() for w in labels.values() if w.text().strip())


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_app_says_the_defect(preset, monkeypatch, win):
    _arm(monkeypatch, "support")
    res = _run(preset)
    assert res.defects_only
    sh, (sev, line), blob = _finish(win, res)
    assert sev == "fail" and line.startswith("The optimizer finished — no design could be checked, a defect of the "
                                             "program (Optimize for AJ… says which check). 1 design route failed: "
                                             "support check"), line
    assert sh.empty._title.text() == "No design could be checked (a defect of the program)"
    assert blob.count("could not be completed") == 1 and "budget" not in blob.lower(), blob
