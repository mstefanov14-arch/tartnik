"""
Blind QA (v0.8 desktop app) — the STL workflow end to end, as the README (*The desktop app*, *Big models*,
*Size-to-fit*) and Mike's brief (docs/GUI_BRIEF_2026-10-30.md §5, §6) promise it: open → model facts → size →
suggestion → estimate → the three-values gate → slice → numbers equal the pipeline's → cancel → re-slice → cache;
the inline large-slice confirmation (GUI_PARITY: "Enter / Esc").
"""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402

from ajslice.tests.blind.test_v08_gui_common import (BOWL30, TILT30, VERTICAL, click_slice, load, press, pump,  # noqa: E402
                                                     settle, tile_values, toasts, type_into, visible_text, wait,
                                                     win)  # noqa: F401  (fixture)

#: work-package (2026-11-14; brief work-package, T-d, maintainer "Keep the plan" recorded date): one window for this module, reset
#: between tests, and the app's slices shared (test_v08_gui_common.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def _counts(statuses):
    out = {"ok": 0, "warn": 0, "fail": 0}
    for s in statuses:
        sev = str(getattr(s.severity, "value", s.severity)).lower()
        out["ok" if sev in ("ok", "info") else sev] += 1
    return out


def test_model_facts_and_suggestion_equal_the_helpers(win):
    from ajslice.ui import _helpers as H
    load(win, TILT30, confirm=False)
    m = win.model
    assert m is not None and m.disp == TILT30.name
    facts = visible_text(win.model_card.facts)
    # v1.4 (item 5 / R15, 2026-11-08), pinned wording changed: the extents as loaded in µm, as every length the app
    # shows (the file's own numbers, read as mm, are the row's tooltip). Was: "0.8128 × 0.06 × 0.4 mm" in facts
    assert "812.8 × 60 × 400 µm" in facts                    # as loaded (file units = mm, shown in µm)
    assert "µm" in facts                                       # after the size: µm for user lengths
    prof = win.settings.state().prof
    sug = H.suggest_for(m.mesh, prof, 0.95)
    assert win.model_card.suggestion()["scale"] == pytest.approx(sug["scale"])
    assert win.model_card.suggestion()["n_layers"] == sug["n_layers"]
    assert win.est is not None and win.est["n_layers"] == sug["n_layers"]
    # v1.2 (item 8, 2026-11-05): the app marks its own numbers as estimates ("Estimate", "(est.)"), files keep "(ours)"
    assert "Estimate" in win.inspector.action.estimate.text()


def test_three_values_gate_blocks_until_confirmed(win):
    load(win, TILT30, confirm=False)
    assert not win.inspector.action.primary.isEnabled()
    assert "Confirm your values first" in visible_text(win.inspector.action)
    assert "3 to confirm" in win.header.confirm_chip.text()
    win.settings.confirm.setChecked(True)
    settle(win)
    assert win.inspector.action.primary.isEnabled()
    assert win.header.confirm_chip.text() == "Values confirmed"
    assert set(win.settings.state().prof.user_supplied) >= {"droplet_um", "layer_height_um", "critical_angle_deg"}


def test_fit_in_a_box_and_separate_height_equal_sizing(win):
    from ajslice.ui import _helpers as H
    load(win, TILT30)
    mc = win.model_card
    type_into(mc.fit_w, "400")                                 # typing a limit switches the size to the box
    type_into(mc.fit_h, "150")
    mc.fit_sep.setChecked(True)
    settle(win)
    assert mc.mode.current() == "fit"
    fit, err = H.fit_for(win.model.info.extents_mm, 400.0, None, 150.0, True,
                         win.settings.state().prof.layer_height_um)
    assert err is None
    assert win.est["scale"] == pytest.approx(fit.scale)
    # v1.3 (item 3, 2026-11-07), pinned wording changed: the Size step's fit shows one line ("400 × 30 × 150 µm · 75
    # layers"); the fit's whole sentence is that line's tooltip. Was: assert fit.line() in visible_text(mc)
    vis = visible_text(mc)
    assert f"{fit.n_layers:,} layers" in vis and f"{fit.size_um[0]:,.0f} × {fit.size_um[1]:,.0f} × " in vis
    assert fit.line().split(": ", 1)[1] in mc.fit_line.toolTip()


def test_slice_numbers_equal_the_pipeline(win):
    from ajslice import pipeline
    load(win, TILT30)
    click_slice(win)
    ps = win.ps
    assert ps is not None and ps.kind == "stl"
    prof = win.settings.state().prof
    ref = pipeline.slice_stl(TILT30, prof, scale=float(win.model_card.suggestion()["scale"]),
                             name=win.model_card.name.text())
    assert ps.plan.n_layers == ref.plan.n_layers
    assert ps.plan.predicted_features() == ref.plan.predicted_features()
    assert [(r.k0, r.k1, tuple(r.codes)) for r in ps.ranges] == [(r.k0, r.k1, tuple(r.codes))
                                                                 for r in ref.failure_ranges()]
    counts = _counts(ref.layer_status())
    tiles = tile_values(win)
    assert tiles["LAYERS"] == f"{ref.plan.n_layers:,}"
    assert tiles["PREDICTED FEATURES"] == f"{ref.plan.predicted_features():,}"
    assert tiles["FAIL / WARN / OK"].replace(" ", "") == f"{counts['fail']}/{counts['warn']}/{counts['ok']}"
    sb = {k: b.text() for k, b in win.statusbar_w.counts.items()}
    assert sb == {k: f"{counts[k]:,} {k}" for k in ("fail", "warn", "ok")}
    assert "(est.)" in win.statusbar_w.time.text()          # v1.2 (item 8, 2026-11-05): was "(ours)"
    # v1.3 (item 3, 2026-11-07), pinned wording changed: a button says ≤ 3 words ("Up to date"; "Sliced — up to
    # date" leads its tooltip). Was: assert win.inspector.action.primary.text() == "Sliced — up to date"
    # v1.4 (item 5 / R24, 2026-11-08), pinned wording changed: sliced and up to date, the primary slot offers the next
    # step, Export… (as after Use this design). Was: text "Up to date" and the button disabled
    assert win.inspector.action.primary.text() == "Export…"
    assert win.inspector.action.primary.isEnabled() and win.slice_gate()["action"] == "export"


def test_layer_inspector_on_a_fail_layer_is_the_explanation(win):
    from ajslice.ui import _helpers as H
    load(win, BOWL30)
    click_slice(win)
    ps = win.ps
    k = next(i for i, s in enumerate(ps.statuses) if str(getattr(s.severity, "value", s.severity)) == "fail")
    win.ws.set_layer(k)
    assert wait(lambda: win.inspector.layer.title.text() == f"Layer {k:,}", 5)
    ex = H.explain_for(ps.result, ps.plan, k, ps.statuses[k])
    assert win.inspector.layer.text.text() == H.no_fail_start(ex["ex"].text)
    assert "Why does layer" in win.inspector.layer.question.text()
    # v1.0 (B1): the explanation, its spots and caption sit in the layer's "Why" dropdown (process rule: the full
    # rationale in a dropdown) — one click opens it, then the spots table is on screen as in v0.8
    win.inspector.layer.why.toggle()
    assert win.inspector.layer.spots.isVisible()
    assert win.inspector.layer.spots_model.rowCount() == len(ex["ex"].spots)


def test_cancel_mid_slice_writes_nothing_and_keeps_the_previous_result(win):
    load(win, VERTICAL)
    click_slice(win)
    before = win.ps.key
    type_into(win.model_card.height, "7000")                   # 3,500 layers: asks first, then slow enough to cancel
    settle(win)
    win.inspector.action.primary.click()
    wait(lambda: win.inspector.action.page() == "confirm", 30)
    win.inspector.action.confirm.b_go.click()
    assert wait(lambda: win.job is not None and (win.job.snapshot().get("fraction") or 0) > 0.02, 120)
    win.inspector.action.progress.cancel.click()
    assert wait(lambda: win.job is None, 120)
    settle(win)
    assert win.ps is not None and win.ps.key == before
    assert any("cancelled" in t.lower() and "nothing written" in t.lower() for t in toasts(win))
    assert "cancelled" in win.statusbar_w.job.text()


def test_reslice_with_changed_settings_marks_stale_then_cache(win):
    load(win, TILT30)
    click_slice(win)
    first = win.ps.key
    row = win.settings.rows()["clearance_um"]
    type_into(row.field, "75")
    settle(win)
    assert win.inspector.stale.isVisible()
    assert win.inspector.action.primary.isEnabled()
    click_slice(win)
    assert win.ps.key != first and win.ps.plan.profile.clearance_um == 75.0
    type_into(row.field, "60")
    settle(win)
    win.inspector.action.primary.click()
    settle(win)
    assert win.ps.key == first                                  # shown from the result cache
    assert any("from the cache" in t for t in toasts(win))


def _to_confirmation(win):
    load(win, VERTICAL)
    type_into(win.model_card.height, "7000")                   # 3,500 layers > 3,000
    settle(win)
    win.inspector.action.primary.click()
    assert wait(lambda: win.inspector.action.page() == "confirm", 60)
    settle(win)


def test_large_slice_confirmation_escape_cancels(win):
    """GUI_PARITY: the inline confirmation card takes Enter / Esc."""
    _to_confirmation(win)
    press(win, Qt.Key.Key_Escape)
    assert win.inspector.action.page() != "confirm", "Esc left the large-slice confirmation open"
    assert win.job is None


def test_large_slice_confirmation_enter_continues(win):
    _to_confirmation(win)
    press(win, Qt.Key.Key_Return)
    started = win.job is not None
    if started:
        win.job.cancel()
        wait(lambda: win.job is None, 60)
    assert started, "Enter on the large-slice confirmation did not start the slice"


def test_model_view_stays_available_after_visiting_parametric(win):
    """Round 2 (#30): per-source results — back in Slice STL the loaded model's 3D Model view must still be there."""
    load(win, TILT30)
    click_slice(win)
    assert win.ws.mode_btns["model"].isEnabled()
    win.set_source("param")
    win.struct_card.kind.set_current("pad")
    win.struct_card._kind_picked("pad")
    win.inspector.action.primary.click()
    pump(0.1)
    win.bg.wait_idle(120)
    settle(win)
    win.set_source("stl")
    pump(0.3)
    assert win.ws.mode_btns["model"].isEnabled(), "the Model view is disabled after a visit to Parametric"
    win.ws.set_mode("model")
    assert win.ws.mode() == "model"
