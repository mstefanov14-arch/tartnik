"""1.9 (rows A2d, W34b) in the app: the short-stroke warning's switch is a rule toggle of the settings panel (plain
label, one-line tooltip, no command-line words; saved with the settings like its neighbours, so projects and undo keep
it), and a warning that stands for a run of layers — SHORT, and a folded GAP run — reads in plain words naming the
run's layers wherever the app lists flags: the Flags tab's rows, the Inspect tab's sentences and the layer panel.

Geometry: SYNTHETIC boxes and a ring built in the test (no file), sliced at preset 300-LFP and 300."""
from __future__ import annotations

import os

import pytest
import trimesh
from shapely.geometry import Point, box

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]
LW, JAMB, DOOR, JAMB_LAYERS = 0.0563, 0.1126, 0.25, 40


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _extrude(g, h):
    from ajslice.tests._extrude import extrude
    return extrude(g, h)


def _doorway():
    """Two one-trace jambs 112.6 µm long, JAMB_LAYERS layers, under a one-trace deck."""
    hj, hd = JAMB_LAYERS * 0.002, 0.02
    parts = [_extrude(box(0.0, 0.0, JAMB, LW), hj), _extrude(box(JAMB + DOOR, 0.0, 2 * JAMB + DOOR, LW), hj)]
    deck = _extrude(box(0.0, 0.0, 2 * JAMB + DOOR, LW), hd)
    deck.apply_translation([0.0, 0.0, hj])
    return trimesh.util.concatenate(parts + [deck])


def _ring():
    """A Ø76 µm hole in a 34 µm wall, 10 layers: the one trace narrows the hole on every layer (one GAP run)."""
    ri = 0.038
    return _extrude(Point(0, 0).buffer(ri + 0.034, 64).difference(Point(0, 0).buffer(ri, 64)), 0.02)


def _slice(mesh, preset):
    from ajslice import pipeline
    from ajslice.baseline import _profile
    return pipeline.slice_mesh_obj(mesh, _profile(preset), workers=1, center_xy=False)


# --------------------------------------------------------------------------------------------- the toggle
def test_the_toggle_reads_in_plain_words(qapp):
    from ajslice.gui.settings import HELP, TOGGLES, SettingsPanel
    from ajslice.slicer import short_stroke as SS
    group, text, default = TOGGLES["short_strokes"]
    assert group == "rules" and default is True and len(text.split()) <= 6
    tip = HELP["short_strokes"]
    assert "\n" not in tip and "--" not in tip and "CLI" not in tip and "SHORT" not in tip
    assert f"{SS.SHORT_STROKE_BEAD_WIDTHS:g} bead widths" in tip and "cone" in tip
    s = SettingsPanel(nozzle="300-LFP")
    row = s.toggles()["short_strokes"]
    assert row.box.isChecked() and row.box.toolTip() == tip and row in s._group_rows["rules"]
    assert s.state().prof.short_stroke_check is True


def test_the_toggle_reaches_the_profile_and_is_saved_with_the_settings(qapp):
    from ajslice.gui import undo as U
    from ajslice.gui.settings import SettingsPanel
    s = SettingsPanel(nozzle="300-LFP")
    before = s.state().prof
    s.toggles()["short_strokes"].box.setChecked(False)
    prof = s.state().prof
    assert prof.short_stroke_check is False
    assert "short_stroke_check" not in prof.user_supplied              # a rule, not a value typed
    assert prof.user_supplied == before.user_supplied
    from ajslice.services import helpers as H
    assert H.profile_key(prof) != H.profile_key(before)                # a new slice, not the cached one
    d = U.settings_state(s)                                            # what projects and undo keep
    assert d["toggles"]["short_strokes"] is False
    t = SettingsPanel(nozzle="300-LFP")
    U.apply_settings_state(t, d)
    assert t.toggles()["short_strokes"].box.isChecked() is False and t.state().prof.short_stroke_check is False
    old = dict(d, toggles={k: v for k, v in d["toggles"].items() if k != "short_strokes"})
    u = SettingsPanel(nozzle="300-LFP")
    U.apply_settings_state(u, old)                                     # a project saved before: on, as by default
    assert u.state().prof.short_stroke_check is True
    assert U.key_label("settings.toggles.short_strokes") == "Warn where short lines build cones"


# --------------------------------------------------------------------------------------------- the flags in words
@pytest.mark.parametrize("preset", PRESETS)
def test_a_short_line_names_its_run_where_the_app_lists_flags(qapp, preset):
    from ajslice.gui import adapters as A
    from ajslice.services import helpers as H
    res = _slice(_doorway(), preset)
    plan = res.plan
    short = [f for f in plan.flags if f.code == "SHORT"]
    assert len(short) == 2 and all(f.ajslice_short_run == (0, JAMB_LAYERS - 1) for f in short)
    run = f"0–{JAMB_LAYERS - 1}"
    # the Flags tab: one row for the two jambs' warnings, naming the run
    rows = [g for g in A.group_flag_rows(H.flags_table(plan.flags, {"fail", "warn"})) if g["code"] == "SHORT"]
    assert rows and all(g["layers"] == run for g in rows)
    assert all(g["lead"] == f"Layers {run} · A short line printed on many layers builds up as a cone, not a wall."
               for g in rows), [g["lead"] for g in rows]
    assert all("SHORT" not in g["sentence"] and "--" not in g["tip"] for g in rows)
    # the Inspect tab's sentences
    statuses, ranges = res.layer_status(), res.failure_ranges()
    lines = [ln for ln in A.plain_lines(plan, res.summary(print_time=False), statuses, ranges) if ln.code == "SHORT"]
    assert [ln.sentence for ln in lines] == [f"Layers {run}: a short line printed on many layers builds up as a cone, "
                                             "not a wall."]
    # the layer panel: the run's first layer and a layer inside it
    lv = A.layer_view(plan, 0, statuses, H.explain_for(res, plan, 0, statuses[0]), has_mesh=True)
    assert f"One warning for layers {run}." in lv.sentence
    assert all(o.startswith(f"SHORT (WARN): Layers {run}: a short line printed on many layers builds up as a cone, "
                            "not a wall — ") for o in lv.other if o.startswith("SHORT")), lv.other
    lv = A.layer_view(plan, 7, statuses, None, has_mesh=True)
    assert lv.sentence.endswith(f"Part of the warning on layer 0 (layers {run}): a short line printed on many layers "
                                "builds up as a cone, not a wall.")


@pytest.mark.parametrize("preset", PRESETS)
def test_a_folded_gap_run_names_its_layers(qapp, preset):
    from ajslice.gui import adapters as A
    from ajslice.services import helpers as H
    res = _slice(_ring(), preset)
    plan = res.plan
    warn = [f for f in plan.flags if f.code == "GAP" and f.severity.value == "warn"]
    assert [f.k for f in warn] == [0] and warn[0].ajslice_gap_run == (0, 9)
    rows = A.group_flag_rows(H.flags_table(plan.flags, {"warn"}))
    g = next(r for r in rows if r["code"] == "GAP")
    assert g["layers"] == "0–9" and g["lead"].startswith("Layers 0–9 · ") and "one warning for the run" in g["tip"]
    info = next(r for r in A.group_flag_rows(H.flags_table(plan.flags, {"info"})) if r["code"] == "GAP")
    assert info["layers"] == "1–9"                                     # the run's other layers, one row
    statuses, ranges = res.layer_status(), res.failure_ranges()
    lines = [ln for ln in A.plain_lines(plan, res.summary(print_time=False), statuses, ranges) if ln.code == "GAP"]
    assert [ln.sentence for ln in lines] == ["Layers 0–9: the pattern is finer than one printed line at this size."]
    lv = A.layer_view(plan, 0, statuses, H.explain_for(res, plan, 0, statuses[0]), has_mesh=True)
    assert "One warning for layers 0–9." in lv.sentence
    k = 5
    lv = A.layer_view(plan, k, statuses, H.explain_for(res, plan, k, statuses[k]), has_mesh=True)
    assert "Part of the warning on layer 0 (layers 0–9)" in lv.sentence
    assert "(layers 0–9: one warning, on layer 0)" in (lv.text or "")    # the layer's own words name it too
    assert A._run_line(plan.flags, k, "GAP (INFO): … — no new gap narrows here (layers 0–9: one warning, on layer 0)") \
        .startswith("GAP (INFO): Part of the warning on layer 0 (layers 0–9) — ")


@pytest.mark.tier0
def test_flags_without_a_run_read_as_before():
    """A GAP warning of one layer and any other code: no run named, the rows as before."""
    from ajslice.gui import adapters as A
    rows = [dict(severity="WARN", code="GAP", k=4, message="of the 1 gap(s) …; 1 narrow below the 60 µm clearance — "
                 "the pattern is not kept", x_um=0.0, y_um=0.0, features=""),
            dict(severity="WARN", code="CLEARANCE", k=9, message="edge gap 40 µm < 60 µm on layers 9–12", x_um=0.0,
                 y_um=0.0, features="")]
    g = A.group_flag_rows(rows)
    assert [r["layers"] for r in g] == ["4", "9"]
    assert g[0]["lead"].startswith("Layer 4 · ") and g[1]["lead"].startswith("Layer 9 · ")
    assert A._run_line([], 4, "CLEARANCE (WARN): on layers 9–12") == "CLEARANCE (WARN): on layers 9–12"
