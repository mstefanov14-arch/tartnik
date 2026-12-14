"""
Leans judged at the low end of a fitted preset's growth range, in the app: the growth margin is a setting beside the
other process values (saved in undo states and projects like its neighbours); the preset's low end is shown under the
preset; the flags, the Lean tab and the Inspect tab's reasons say in plain words which growth was assumed.

Every preset here is synthetic: made in the test from a shipped preset with a growth range written into it.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")

from ajslice import model as M  # noqa: E402
from ajslice.generators import pillar_grid  # noqa: E402
from ajslice.gui import adapters as A  # noqa: E402
from ajslice.rules.constraints import run_all_checks  # noqa: E402
from ajslice.services import helpers as H  # noqa: E402
from ajslice.services import plain as P  # noqa: E402

from .test_gui_app import qapp  # noqa: E402,F401  (fixture)

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]
# test inputs (a pillar growth range low 2.9 / typical 3.6 µm per layer), never a preset's or a default
LOW, TYPICAL = 2.9, 3.6


@pytest.fixture
def ranged(monkeypatch):
    """register(base) → the id of a SYNTH preset made from `base` with a pillar growth range (removed after)."""
    def register(base, low=LOW) -> str:
        e = json.loads(json.dumps(M.NOZZLE_PRESETS[base]))
        e["label"] = f"SYNTH from {base}"
        e["layer_height_um"], e["pillar_drop_um"] = TYPICAL, TYPICAL
        e["calibration"] = {"growth_range_um": {"pillar": {"low": low, "typical": TYPICAL, "high": 4.6}}}
        pid = f"SYNTH-GLG-{base}"
        monkeypatch.setitem(M.NOZZLE_PRESETS, pid, e)
        return pid
    return register


def _angle_plan(profile):
    plan = pillar_grid(profile, 20, 0.65, 1, col_dx_mm=[0.0, 0.0036, 0.00429])     # 90°, and 45° / 40° at 3.6
    run_all_checks(plan)
    return plan


@pytest.mark.parametrize("base", PRESETS)
def test_the_margin_is_a_process_value_saved_like_its_neighbours(qapp, base):
    from ajslice.gui.settings import HELP, NUM, SettingsPanel
    from ajslice.gui.undo import apply_settings_state, settings_state
    p = SettingsPanel(nozzle=base)
    row = p._rows["growth_margin"]
    assert NUM["growth_margin"][:2] == ("process_more", "Growth margin")
    assert row in p._group_rows["process_more"]                    # beside min trace, clearance, scan speed …
    tip = HELP["growth_margin"]
    assert "\n" not in tip and "--" not in tip and "CLI" not in tip and len(tip) <= 120
    assert row.field.value() == 0.0 and p.state().prof.growth_margin == 0.0
    assert "growth_margin" not in p.state().prof.user_supplied
    assert A.field_tags(p.state().prof, "growth_margin") == [("default", "default")]
    row.field.setValue(0.2)
    p._edited("growth_margin")
    prof = p.state().prof
    assert prof.growth_margin == 0.2 and "growth_margin" in prof.user_supplied
    assert prof.lean_growth_factor(None) == pytest.approx(0.8)
    st = settings_state(p)                                          # what undo and projects keep
    assert st["values"]["growth_margin"] == 0.2
    q = SettingsPanel(nozzle=base)
    apply_settings_state(q, json.loads(json.dumps(st)))
    assert q.state().prof.growth_margin == 0.2
    old = json.loads(json.dumps(st))                                # a state saved before the margin existed
    del old["values"]["growth_margin"]
    apply_settings_state(q, old)
    assert q.state().prof.growth_margin == 0.0


@pytest.mark.parametrize("base", PRESETS)
def test_the_preset_shows_its_low_end(qapp, base, ranged):
    from ajslice.gui.settings import SettingsPanel
    p = SettingsPanel(nozzle=ranged(base))
    assert not p.preset_growth.isHidden()
    assert p.preset_growth.text() == "Leans judged at the measured low end: pillars 2.9 µm per layer (typical 3.6)."
    assert len(p.preset_growth.text()) <= 100 and "2.9" in p.preset_growth.toolTip()
    assert p.state().prof.growth_low_um == {"pillar": {"low": LOW, "typical": TYPICAL}}
    p.set_nozzle(base)                                              # a built-in preset: no range, no line
    assert p.preset_growth.isHidden() and p.preset_growth.text() == ""


@pytest.mark.parametrize("base", PRESETS)
def test_flags_lean_tab_and_reasons_say_which_growth(qapp, base, ranged):
    from ajslice.gui.inspector import LeanTab
    prof = M.ProcessProfile.from_nozzle(ranged(base), critical_angle_deg=40.0, arc_diameter_um=15.0)
    plan = _angle_plan(prof)
    rows = A.group_flag_rows(H.flags_table(plan.flags, {"fail", "warn"}))
    angle = [r for r in rows if r["code"] == "ANGLE"]
    assert {r["features"] for r in angle} == {"C1R0", "C2R0"}       # the 45° and 40° columns at the low end
    for r in angle:
        assert r["sentence"].endswith("judged at the low end of the preset's measured pillar growth, 2.9 µm per "
                                      "layer (typical 3.6).")
    grown = P.growth_assumed(prof)
    assert grown == "2.9 µm per layer: the low end of the measured growth (typical 3.6 µm)"
    tab = LeanTab()
    tab.set_lean(H.lean_table(H.lean_report_for(plan), 40.0), "per-layer lean judged at the low end", grown)
    assert not tab.growth.isHidden() and tab.growth.text() == f"Judged at {grown}."
    assert len(tab.growth.text()) <= 100
    r = P.range_rationale(["ANGLE"], [(1, 19)], "fail", profile=prof,
                          flags=[f for f in plan.flags if f.code == "ANGLE"])
    rows_ = dict(r.rows)
    assert rows_["Growth"] == grown
    assert rows_["Limit"] == "40° from the substrate = 3.46 µm per layer at the growth below"
    # a built-in preset (no range, no margin): the words as before, no growth line
    q = M.ProcessProfile.from_nozzle(base, critical_angle_deg=40.0, arc_diameter_um=15.0, layer_height_um=TYPICAL)
    qplan = _angle_plan(q)
    assert [r for r in A.group_flag_rows(H.flags_table(qplan.flags, {"fail", "warn"})) if r["code"] == "ANGLE"] == []
    assert P.growth_assumed(q) is None
    tab.set_lean(H.lean_table(H.lean_report_for(qplan), 40.0), "per-layer lean from the user's estimate", None)
    assert tab.growth.isHidden()
    assert "Growth" not in dict(P.range_rationale(["SUPPORT"], [(1, 2)], "fail", profile=q, flags=[]).rows)
    assert A.flag_sentence("ANGLE", "fail", "C1R0: 38.0° < critical 40° at k=3 (lean from the 2 um "
                           "layer-height estimate [ASSUMED]; lean (ours))") == A.flag_sentence("ANGLE", "fail")
