"""v1.1 follow-ups after the Phase 3-4 merges (parent): a batch run with a preset the app's library holds.

SYNTHETIC fixtures only."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ajslice import batch as B
from ajslice import model as M

SYNTH = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic"
USER_ID = "300-TEST_user_v01"


@pytest.fixture
def user_preset():
    """A user preset registered in memory, as the app's PresetLibrary.register does (a copy of 300, its own id)."""
    entry = dict(M.NOZZLE_PRESETS[300])
    entry["label"] = "TEST user preset (synthetic)"
    M.NOZZLE_PRESETS[USER_ID] = entry
    yield entry
    M.NOZZLE_PRESETS.pop(USER_ID, None)


def _spec(nozzle):
    return B.BatchSpec(mode="slice", profile={"nozzle": nozzle, "droplet": 30.0, "layer": 2.0, "crit": 40.0},
                       size={"max_height": 100.0})


def _inputs(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    shutil.copy(SYNTH / "SYNTH_cyl_vertical_d60_h400.stl", d / "a.stl")
    inputs, _ = B.collect_inputs([d])
    return d, inputs


def test_batch_runs_with_a_user_preset(user_preset, tmp_path, monkeypatch):
    monkeypatch.delenv("AJSLICE_NOZZLES", raising=False)
    d, inputs = _inputs(tmp_path)
    rep = B.run_batch(_spec(USER_ID), inputs, tmp_path / "out", given=[d])
    j = next(iter(rep.state["jobs"].values()))
    assert j["status"] == "done", j
    table = tmp_path / "out" / B.PRESET_TABLE_NAME
    t = json.loads(table.read_text(encoding="utf-8"))
    assert t["presets"][USER_ID] == user_preset                 # the values the job ran with, kept with the summary
    assert "300" in t["presets"]                                 # the active table is kept as it is
    assert rep.state["preset_table"] == B.PRESET_TABLE_NAME


def test_batch_with_a_table_preset_writes_no_table(tmp_path, monkeypatch):
    monkeypatch.delenv("AJSLICE_NOZZLES", raising=False)
    d, inputs = _inputs(tmp_path)
    rep = B.run_batch(_spec(300), inputs, tmp_path / "out", given=[d])
    assert next(iter(rep.state["jobs"].values()))["status"] == "done"
    assert not (tmp_path / "out" / B.PRESET_TABLE_NAME).exists()
    assert "preset_table" not in rep.state


def test_batch_with_an_unknown_preset_is_refused_in_plain_words(tmp_path, monkeypatch):
    monkeypatch.delenv("AJSLICE_NOZZLES", raising=False)
    d, inputs = _inputs(tmp_path)
    with pytest.raises((B.BatchError, ValueError), match="not in the preset table"):   # check_spec says so first
        B.run_batch(_spec("300-TEST_nowhere"), inputs, tmp_path / "out", given=[d])


# --------------------------------------------------------------------------- #
# a range sentence names only the layers its reason is true of (F2's report: a reopened design's 7 CLEARANCE layers
# inside 205 stair-step OVERHANG layers read "Layers 1–210: two features sit so close")
# --------------------------------------------------------------------------- #
def test_a_warn_run_is_split_by_each_layers_own_reason():
    from types import SimpleNamespace

    from ajslice.model import Flag, Severity
    from ajslice.progress import FailureRange
    from ajslice.ui import plain as P
    # as in the reopened file: OVERHANG is a whole-model flag + each layer's status code; CLEARANCE flags on 7 layers
    fl = [Flag(Severity.WARN, "OVERHANG", "the model has downward-facing faces", k=None)]
    fl += [Flag(Severity.WARN, "CLEARANCE", f"P00{k % 3}: 41 µm gap at k={k}", k=k) for k in range(50, 57)]
    st = [SimpleNamespace(k=k, severity="warn", z_mm=0.002 * (k + 1),
                          codes=("CLEARANCE",) if 50 <= k <= 56 else ("OVERHANG",)) for k in range(1, 211)]
    rng = [FailureRange(1, 210, 0.004, 0.422, "warn", ("CLEARANCE", "OVERHANG"), 210)]
    gs = P.group_ranges(rng, fl, max_groups=0, statuses=st)
    assert [(g.code, g.runs) for g in gs] == [("OVERHANG", [(1, 49), (57, 210)]), ("CLEARANCE", [(50, 56)])]
    assert gs[0].n_layers == 203 and gs[1].n_layers == 7
    assert gs[0].sentence().startswith("Layers 1–49 and 57–210: ")
    assert gs[1].sentence().startswith("Layers 50–56: ")
    before = P.group_ranges(rng, fl, max_groups=0)                       # without statuses: the range as given
    assert [(g.code, g.runs) for g in before] == [("CLEARANCE", [(1, 210)])]


# --------------------------------------------------------------------------- #
# the CLI's optimized STL is written like the app's Export (F2's report → F1's save_candidate): header + checked mesh
# --------------------------------------------------------------------------- #
def test_save_candidate_writes_the_design_header_and_reopens_without_a_new_fail(tmp_path):
    import trimesh

    from ajslice.model import ProcessProfile
    from ajslice.optimize import stack as S
    from ajslice.optimize.candidates import save_candidate
    from ajslice.tests.cachekit import cached_optimize
    opt = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl"
    prof = ProcessProfile.from_nozzle("300-LFP")
    # 2026-11-14, T-d (process rule, design rule: a shared cached run): through the test cache, the same mesh, profile
    # and options as before (and as `test_v11_core3d.py`'s mushroom / solid / 300-LFP run); was `optimize(…)` here
    cands = cached_optimize(trimesh.load(str(opt)), prof, intent="solid", operators=("widen_below",))
    assert cands
    c = cands[0]
    paths = save_candidate(c, tmp_path / "c1")
    data = paths["stl"].read_bytes()
    hd = S.read_design_header(data)
    assert hd is not None and hd["name"] == c.result.plan.name             # a reopened file is known as a design
    back = trimesh.load(str(paths["stl"]))
    assert back.is_watertight
    assert S.reopen_fail_layers(back, prof) == set()                       # the design has 0 FAIL; so does the file


# --------------------------------------------------------------------------- #
# the other intent's outcome reaches the next run (each run is its own process: F1's memory of it is per process)
# --------------------------------------------------------------------------- #
def test_run_task_passes_other_outcome_only_when_optimize_takes_it():
    from types import SimpleNamespace

    from ajslice.optimize import worker as W
    seen = {}

    def opt_new(source, profile, *, intent, target_height_mm, max_width_mm, allow_removal, progress=None, cancel=None,
                chain_budget_s=None, other_outcome=None):
        seen["other_outcome"] = other_outcome
        return []

    def opt_old(source, profile, *, intent, target_height_mm, max_width_mm, allow_removal, progress=None, cancel=None):
        seen["old"] = True
        return []

    prm = dict(intent="preserve", target_height_mm=0.5, max_width_mm=8.0, allow_removal=False,
               other_outcome={"intent": "solid", "candidates": 0, "reason": "ANGLE", "design": None})
    C = SimpleNamespace(optimize=opt_new, diagnose=lambda *a, **k: None)
    W.run_task(C, None, None, prm, None)
    assert seen["other_outcome"] == prm["other_outcome"]
    W.run_task(SimpleNamespace(optimize=opt_old, diagnose=lambda *a, **k: None), None, None, prm, None)
    assert seen.get("old")                                                 # an older optimize() is called without it


def test_the_sheet_keeps_each_intents_outcome_for_the_other_run():
    pytest.importorskip("PySide6")
    from types import SimpleNamespace

    from ajslice.gui.optimizer import OptimizerSheet as OS
    sh = SimpleNamespace(ps=SimpleNamespace(key=("stl", "m.stl")), _run_prm=None, _run_prof="300-LFP")
    for name in ("_outcome_key", "other_outcome", "_keep_outcome"):
        setattr(sh, name, getattr(OS, name).__get__(sh))
    prm = dict(intent="solid", target_height_mm=0.5, max_width_mm=8.0, allow_removal=False)
    sh._run_prm = dict(prm)
    oc = {"intent": "solid", "candidates": 0, "reason": "ANGLE@141", "design": None}
    sh._keep_outcome({"raw": SimpleNamespace(outcome=oc)})
    assert sh.other_outcome(dict(prm, intent="preserve"), "300-LFP") == oc           # the preserve run gets it
    assert sh.other_outcome(dict(prm, intent="solid"), "300-LFP") is None            # its own intent never
    assert sh.other_outcome(dict(prm, intent="preserve", target_height_mm=0.66), "300-LFP") is None   # another size
    assert sh.other_outcome(dict(prm, intent="preserve"), "300") is None             # another profile
