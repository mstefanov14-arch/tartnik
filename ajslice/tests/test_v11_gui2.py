"""
v1.1 Phase 2: the GUI's Lattice page, the Electrode metrics card and the Phase 1 GUI fixes
(docs/GUI.md "v1.1 Phase 2", docs/LATTICE.md).

* Lattice — every offered family's card is built from `lattice.lattice_params` (its defaults passed explicitly: a
  truss keeps its square grid), log-pile is never offered, a strut angle below the critical angle shows the plain limit
  under its field and Generate waits, a 3 × 3 lattice of each family generates with 0 FAIL at preset 300 (40°) and at
  300-LFP (55°) with `lattice.check_lattice` as the self-check, the height line and the live estimate match the plan,
  a long print is amber but never blocked, Cancel stops a running Generate;
* Electrode — the card's rows are "(ours)"; the areal loading is [MISSING] without the ink and a number with a test ink
  (made-up values, named so), the ink is not saved; the compare panes carry the card too;
* Part 4 — the compare-pane caption is the candidate's own label, an unsaved design has no ".stl", the sheet's subtitle
  names the joint gaps, the contract lists the optional workspace members, an articulated model shows BOTH approaches;
* Part 3 — Calibrate from images: the classifier's reading stays "proposed" until confirmed (corrections kept), two
  clicks on the scale bar + its typed label, anchors by clicks, the review table (below 0.5 unticked, edits and
  unticks reach the sheet), never the image folder, the colour-map heights labelled and their substrate ring drawn,
  Fit this sheet runs calibrate-fit; raw images unchanged.

SYNTHETIC inputs only (lattices generated here, the committed synthetic fixtures and images, the contract stub
optimizer).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")

import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from ajslice import lattice as L  # noqa: E402
from ajslice.gui import lattice_page as LP  # noqa: E402
from ajslice.gui import param_panel as PP  # noqa: E402
from ajslice.model import ProcessProfile, Severity  # noqa: E402
from ajslice.ui import plain as P  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401
from .test_v10_gui_optimizer import run_sheet, sliced_mushroom, stub  # noqa: E402,F401
from .test_v11_gui import link_pair_candidate, use_first  # noqa: E402

#: a TEST ink — made-up numbers, not a measured ink (never a "typical" value)
TEST_INK = {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "name": "TEST ink (made-up values)"}


def p40():
    """The app profile: preset 300 with his values (droplet 30 µm, layer 2 µm, critical 40°)."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                     # 55° [ASSUMED] in the preset table


def lattice_page(win, family: str, n: int = 3, **values):
    win.settings.set_values({"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0}, nozzle=300)
    win.settings.confirm.setChecked(True)
    pump(0.3)
    win.set_source("param")
    sc = win.struct_card
    sc.kind.set_current("lattice", emit=True)
    pump(0.05)
    lp = sc.lattice
    lp.set_family(family)
    f = lp.form()
    f.set_value("nx", n)
    f.set_value("ny", n)
    for k, v in values.items():
        f.set_value(k, v)
    pump(0.05)
    return lp


# --------------------------------------------------------------------------- #
# Part 1 — the Lattice page
# --------------------------------------------------------------------------- #
def test_lattice_cards_are_built_from_lattice_params_with_their_own_defaults(qapp, monkeypatch):
    assert LP.offered_kinds() == ("pillar_strut", "truss", "cellular")
    monkeypatch.setattr(L, "OFFERED_KINDS", ("pillar_strut", "logpile", "truss"), raising=False)
    assert "logpile" not in LP.offered_kinds()                       # never offered in v1.1
    monkeypatch.undo()
    page = LP.LatticePage()
    assert [page.family.itemData(i) for i in range(page.family.count())] == list(L.OFFERED_KINDS)
    assert [page.family.itemText(i) for i in range(page.family.count())] == [L.LATTICE_LABELS[k] for k in
                                                                              L.OFFERED_KINDS]
    for kind in L.OFFERED_KINDS:
        form = page.forms[kind]
        names = [p["name"] for p in L.lattice_params(kind) if p["name"] != "name"]
        assert set(form.fields) == set(names), kind
        vals = form.values()
        for p in L.lattice_params(kind):
            if p["name"] != "name":
                assert vals[p["name"]] == p["default"], (kind, p["name"])
        kw = LP.lattice_kwargs(kind, vals)
        assert kw["cell_shape"] == L.CELL_SHAPES[kind][0]           # explicit: a truss is square, never hex
        for p in L.lattice_params(kind):                             # every default goes to lattice() explicitly
            if p["default"] is not None and p["name"] != "name":
                assert kw[p["name"]] == p["default"], (kind, p["name"])
    assert LP.lattice_kwargs("truss", page.forms["truss"].values())["cell_shape"] == "square"
    page.deleteLater()


def test_lattice_angle_below_the_critical_angle_shows_the_limit_and_generate_waits(win):
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    lp = lattice_page(win, "pillar_strut", strut_angle_deg=35.0, cell="x")
    reason = win.struct_card.invalid_reason()
    assert reason and "40°" in reason and "Nearest valid: 40°" in reason
    row = lp.form().rows["strut_angle_deg"]
    # v1.3 fix round (2026-11-07), pinned wording changed: the field's message is short (the gate below says the whole
    # sentence, once). Was: assert row.message() and "critical angle (40°)" in row.message()
    assert row.message() == "Min 40° (critical angle)"                       # inline, under its own field
    win._update_action()
    bar = win.inspector.action
    assert not bar.primary.isEnabled() and "Nearest valid" in bar.gate._text.text()
    assert lp.form().fields["strut_angle_deg"].value() == 35.0               # never clamped
    lp.form().set_value("strut_angle_deg", 45.0)
    pump(0.05)
    assert win.struct_card.invalid_reason() is None and not row.message()
    win._update_action()
    assert bar.primary.isEnabled()
    # the live hints: θc of the active profile, the tier height, the footprint
    lim = LP.lattice_limits("pillar_strut", p40(), lp.values())
    assert lim["strut_angle_min_deg"] == 40.0 and lim["strut_angle_deg"] == 45.0
    # a height too low for the tiers: the generator's nearest valid height, under the Height field
    lp.form().set_value("strut_angle_deg", None)
    lp.form().set_value("height_um", 100.0)
    pump(0.05)
    msg = lp.form().rows["height_um"].message()
    assert "Nearest valid: height ≥ 338 µm" in msg, msg


@pytest.mark.parametrize("profile", ["300", "300-LFP"])
def test_lattice_3x3_of_each_family_generates_0_fail_with_check_lattice(qapp, monkeypatch, profile):
    prof = p40() if profile == "300" else lfp()
    calls = []
    real = L.check_lattice

    # 2026-11-30 (1.8.1): the stand-in takes and passes on the `cancel` keyword that 1.7.2 gave `check_lattice`
    # (was `spy(plan)` / `real(plan)`, which raised TypeError on the GUI's `cancel=` call); what it checks is unchanged
    def spy(plan, **kw):
        import inspect
        calls.append(inspect.stack()[1].function)
        return real(plan, **kw)
    monkeypatch.setattr(L, "check_lattice", spy)
    for kind in L.OFFERED_KINDS:
        vals = dict(LP.family_defaults(kind), nx=3, ny=3)
        est = LP.estimate(kind, prof, vals)
        assert not est.get("error"), est
        calls.clear()
        g = PP.generate("lattice", dict(family=kind, values=vals, name=None), prof, 1, None)
        plan = g["plan"]
        # 2026-12-13 (1.9): Generate runs the lattice self-check once, the one `lattice()` ends with (the page ran it a
        # second time on the same plan); was `"generate_lattice" in calls` — now: exactly once, from the generator
        assert calls == ["lattice"]                                # the GUI's own self-check is check_lattice
        assert g["check"] == "lattice.check_lattice" and plan.self_check == "lattice.check_lattice"
        assert getattr(plan, "lattice_support", {}).get("layers_checked", 0) > 0     # SUPPORT kept
        assert not [f for f in plan.flags if f.severity == Severity.FAIL], (kind, profile)
        assert g["status"]["statuses"] and all(s.severity != "fail" for s in g["status"]["statuses"])
        # what the card said before Generate is what Generate made
        assert est["features"] == plan.predicted_features(), (kind, profile)
        assert est["n_layers"] == plan.n_layers == LP.body_layers(kind, prof, vals), (kind, profile)
        assert est["name"] == plan.name and plan.name.startswith("Lattice_")
        if kind in LP.STRUT_KINDS:                                  # every strut at ≥ the active critical angle
            lo = plan.lattice_info["strut_angle_built_deg"][0]
            assert lo >= float(prof.critical_angle_deg) - 1e-6


def test_lattice_height_line_and_generated_plan_in_the_window(win):
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    lp = lattice_page(win, "pillar_strut", cell="x")
    est = lp.estimate_now()
    tall_before = lp.tall.text()
    assert tall_before.startswith("≈ 338 µm tall at 2 µm per layer · 169 layers"), tall_before
    assert lp.name.text() == est["name"] == "Lattice_PS_X_Hex_400um_3x3x1"
    win.generate()
    settle(win, 240)
    ps = win.ps
    assert ps is not None and ps.struct_kind == "lattice" and ps.plan.name == "Lattice_PS_X_Hex_400um_3x3x1"
    assert lp.tall.text() == LP.height_text(ps.plan.n_layers, ps.plan.profile) and ps.plan.n_layers == 169
    assert ps.plan.n_layers * 2.0 == pytest.approx(338.0)
    assert not [f for f in ps.plan.flags if f.severity == Severity.FAIL]
    # cellular: layers + height (A5 style)
    lp.set_family("cellular")
    lp.form().set_value("nx", 3)
    lp.form().set_value("ny", 3)
    lp.form().set_value("layers", 12)
    pump(0.05)
    assert lp.tall.text().startswith("≈ 24 µm tall at 2 µm per layer · 12 layers")


def test_lattice_long_print_is_amber_but_never_blocked_and_cancel_stops_generate(win):
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    lp = lattice_page(win, "pillar_strut", 10, cell="x")
    t0 = time.monotonic()
    est = lp.estimate_now()
    # 2026-11-14, (seconds become counts of work; seconds are reported): was
    # `assert time.monotonic() - t0 < 30` — the column replay, not a full build — asserted now by the route the
    # estimate took (`estimate()`'s "how": the replay, never `lattice()`)
    print(f"lattice estimate: {time.monotonic() - t0:.1f} s (reported, not asserted)")
    assert est["how"] == "the generator's column steps (no design, no check)", est.get("how")
    assert est["features"] == 127009                                 # 10 × 10 hex X at 40° (127k)
    sev, txt = LP.estimate_line(est)
    # v1.3 fix round (2026-11-07): the line is one line; the advice is its tooltip. Was: … and "fewer cells" in txt
    # v1.2 (2026-11-05): the app marks its numbers (est.) (was (ours))
    assert sev == "warn" and "of printing (est.)" in txt and "127k drops" in txt
    assert "Fewer cells" in lp.est.toolTip()
    assert est["seconds"] > L.LONG_PRINT_WARN_S and est.get("warn")             # L's own warning, same threshold
    assert lp.est.isVisible() and win.struct_card.invalid_reason() is None
    win._update_action()
    assert win.inspector.action.primary.isEnabled()                  # never capped or blocked
    before = win.ps
    win.generate()
    pump(0.6)
    bar = win.inspector.action
    assert win.bg.job("generate") is not None and bar.cancel.isVisible() and "Generating" in bar.gate._text.text()
    assert win.a_cancel.isEnabled()
    job = win.bg.job("generate")
    assert win.cancel_generate()
    assert job.join(20), "the generator thread did not stop"
    pump(0.2)
    assert win.bg.job("generate") is None and not bar.cancel.isVisible() and win.ps is before
    assert any("cancelled" in t.text.text() for t in win.toasts.toasts())


def test_threadjob_cancel_raises_in_the_thread():
    from ajslice.gui.tasks import JobCancelled, ThreadJob

    def spin(s, cancel_token=None):
        t0 = time.monotonic()
        n = 0
        while time.monotonic() - t0 < s:
            if cancel_token is not None:
                cancel_token.check()
            n += 1
            time.sleep(0.002)
        return n
    j = ThreadJob(spin, 30.0)
    time.sleep(0.2)
    assert j.cancel() and j.join(5)
    assert isinstance(j.future.exception(), JobCancelled)
    j2 = ThreadJob(spin, 0.05)
    assert j2.join(5) and j2.future.result() > 0 and not j2.cancel()


def test_plain_lattice_limit_texts():
    lt = P.lattice_limit_text("strut angle 35° is below the critical angle 40° of the active profile (preset 300): "
                              "struts lean at the critical angle or MORE (Mike 2026-11-02) — nearest valid: 40°")
    assert lt.field == "strut_angle_deg" and lt.nearest == "40°" and "Mike" not in lt.line()
    lt = P.lattice_limit_text("the 2 x 2 hex grid does not cover the 1200 µm trim circle: the rim would stand apart "
                              "from the cells — nearest valid: nx ≥ 5 and ny ≥ 5 (or a smaller trim circle)")
    assert lt.field == "nx" and "cells in x ≥ 5 and cells in y ≥ 5" in lt.line()


# --------------------------------------------------------------------------- #
# Part 2 — the Electrode card
# --------------------------------------------------------------------------- #
def test_electrode_card_rows_are_ours_loading_missing_without_ink_and_a_number_with_it(win):
    from ajslice.gui.electrode_card import MISSING_TEXT
    lp = lattice_page(win, "cellular")
    lp.estimate_now()
    win.generate()
    settle(win, 240)
    card = win.inspector.electrode
    assert wait(lambda: card.metrics is not None, 60)
    assert card.isVisible() and not card.expanded()              # folded by default: the inspector stays ≤ 60 words
    assert "est." in card.fold._summary.text() and "solid" in card.fold._summary.text()  # v1.3 (2026-11-06): one "est." badge on the card, not on every row
    card.fold.header_button().click()
    assert card.expanded()
    rows = dict(card.texts())
    assert list(rows)[:5] == ["Solid volume", "Footprint", "Solid fraction", "Surface / footprint", "Height"]
    assert all("(est.)" not in v and "(ours)" not in v for v in rows.values()), rows  # v1.3 (2026-11-06): one "est." badge on the card, not on every row
    assert rows["Areal loading"] == MISSING_TEXT and card.ink_btn.isVisible()
    assert card.how.isVisible()                                      # "How measured" holds every basis
    # the TEST ink (made-up values): the loading is a number; nothing about it is saved
    win.settings.set_ink(TEST_INK)
    assert win.settings.ink() == TEST_INK
    assert wait(lambda: card.metrics is not None and card.metrics.get("areal_loading_mg_cm2") is not None, 60)
    m = card.metrics
    from ajslice.electrode import electrode_metrics
    ref = electrode_metrics(win.ps.plan, win.ps.plan.profile, ink=TEST_INK)
    assert m["areal_loading_mg_cm2"] == pytest.approx(ref["areal_loading_mg_cm2"])
    assert dict(card.texts())["Areal loading"].endswith("mg cm⁻²")  # v1.3 (2026-11-06): one "est." badge on the card, not on every row
    assert not any("ink" in k.lower() for k in win.prefs.s.allKeys())          # kept for the session only
    win.settings.set_ink(None)
    assert wait(lambda: card.metrics is not None and card.metrics.get("areal_loading_mg_cm2") is None, 30)
    assert dict(card.texts())["Areal loading"] == MISSING_TEXT
    card.fold.header_button().click()                            # folded again; Engineering detail opens it
    win.set_engineering(True)
    assert card.expanded()
    win.set_engineering(False)
    assert not card.expanded()


def test_electrode_card_on_a_sliced_model_and_in_the_compare_panes(win, stub, monkeypatch):
    from ajslice.gui import electrode_card as EC
    sliced_mushroom(win)
    card = win.inspector.electrode
    assert wait(lambda: card.metrics is not None, 60) and card.isVisible()
    assert dict(card.texts())["Solid volume"].endswith("mm³")  # v1.3 (2026-11-06): one "est." badge on the card, not on every row
    prof = win.settings.state().prof
    j, s = link_pair_candidate(prof), link_pair_candidate(prof, fused=True)
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [j, s])
    sh = run_sheet(win)
    panes = [p for p in sh.panes if p.candidate is not None]
    assert panes and all(p.electrode is not None for p in panes)
    win.bg.wait_idle(60)
    pump(0.1)
    for p in panes:
        rows = dict(p.electrode.texts())
        assert rows.get("Solid volume", "").endswith("mm³") and rows["Areal loading"] == EC.MISSING_TEXT  # v1.3 (2026-11-06): one "est." badge on the card, not on every row


# --------------------------------------------------------------------------- #
# Part 4 — the Phase 1 GUI fixes
# --------------------------------------------------------------------------- #
def test_p4_1_compare_caption_is_the_candidates_own_label_and_links_show_their_style(win, stub, monkeypatch):
    from ajslice.gui import design as D
    from ajslice.gui import optimizer as O
    sliced_mushroom(win)
    prof = win.settings.state().prof
    j, s = link_pair_candidate(prof), link_pair_candidate(prof, fused=True)
    rep = j.ops[0]
    rep.params["jointed_label"] = "Jointed (1 of 1 link move)"          # G5's own label
    rep.params["links"] = [{"style": "bracket", "captured": True, "gap_um": 100.0}]
    rep.params["styles"] = {"chevron": 0, "bracket": 1}
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [j, s])
    sh = run_sheet(win)
    pj = sh.panes[1]
    assert pj.title.text() == "A · Jointed (1 of 1 link move)"
    for md in (pj.md_plain, pj.md_heat, pj.md_bodies):
        if md is not None:
            assert md.name == "Jointed (1 of 1 link move)" and "Chevron" not in md.name
    assert sh.panes[2].md_plain.name == "Solid body (links fused)"
    rows = dict(O.changes_rationale(j).rows)
    assert any(k.startswith("Joints (1 strut bracket)") for k in rows), rows
    assert D.links_of(j)[0].text == "joint (bracket, 100 µm open)"
    rep.params["links"] = [{"style": "chevron", "captured": False}]   # a joint whose arch does not capture
    assert D.links_of(j)[0].text == "joint that does not capture (chevron)" and not D.links_of(j)[0].moves
    # v1.1.1 FIX11: parts the original leaves apart are never called a joint; the styles count in plurals
    rep.params["links"] = [{"style": "chevron", "captured": False, "moves": False, "state": "separate",
                            "gap_um": 161.0}]
    assert D.links_of(j)[0].text == "separate parts, as in the original (161 µm open)" and not D.links_of(j)[0].moves
    rep.params["styles"] = {"chevron": 0, "bracket": 0, "hook": 5}
    assert D.joint_styles_text(j) == "5 hooks"
    rep.params["styles"] = {"chevron": 2, "bracket": 1, "hook": 0}
    assert D.joint_styles_text(j) == "2 chevrons + 1 strut bracket"


def test_p4_2_an_unsaved_design_has_no_file_extension_until_export(win, stub):
    sliced_mushroom(win)
    sh, cand = use_first(win)
    stem = cand.result.plan.name
    line = win.model_card.file_line.text()
    assert line.startswith(f"{stem}  ·  ") and ".stl" not in line and "not saved" in line
    assert win.model.disp == stem
    win.open_export()
    xs = win._export_sheet
    assert wait(lambda: xs.bundle is not None and xs.stl is not None, 120)
    xs.b_all.click()
    pump(0.2)
    line = win.model_card.file_line.text()
    assert line == f"{stem}.stl  ·  saved" and "not saved" not in line
    assert win.model.saved_to


def test_p4_3_the_sheet_subtitle_names_the_joint_gaps(win, stub):
    from ajslice.gui import optimizer as O
    assert "Nothing is removed except the open gaps of a jointed design" in O.SUBTITLE
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    texts = [w.text() for w in sh.findChildren(type(sh.summary))]
    # v1.3 (2026-11-07), pinned wording changed: the subtitle shows one short line; the full SUBTITLE (with
    # the joint gaps) is its tooltip. Was: assert any("except the open gaps of a jointed design" in t for t in texts)
    assert "except the open gaps of a jointed design" in sh.subtitle.toolTip() and sh.subtitle.text() in texts
    assert not any(t.endswith("Nothing is removed; the original stays as it is.") for t in texts)


def test_p4_4_contract_lists_the_optional_workspace_members(win):
    from ajslice.gui import contracts as C
    want = {"watch", "toggle_watch", "stop_watch", "set_watch_end", "watch_end", "set_skip_repeats",
            "print_step_layer", "save_video_dialog", "set_escape_enabled"}
    assert want <= set(C.WorkspaceAPI.optional_methods)
    assert C.WorkspaceAPI.optional_keywords["show_model"] == ("face_rgba", "legend")
    assert C.check_workspace(win.ws) == []
    assert all(C.optional_members(win.ws)[m] for m in want)
    assert C.takes_keywords(win.ws, "show_model")

    class OldFake:                                         # a v0.8-style fake: no optional members, old show_model
        layerChanged = modeChanged = openRequested = fileDropped = parametricRequested = viewSaved = object()

        def show_model(self, mesh, *, face_mask=None, scale=1.0, name=""):
            pass
    fake = OldFake()
    for m in C.WorkspaceAPI.methods:
        if not hasattr(fake, m):
            setattr(fake, m, lambda *a, **k: None)
    assert C.check_workspace(fake) == []                   # still meets the contract
    assert not any(C.optional_members(fake).values()) and not C.takes_keywords(fake, "show_model")


def rerun(sh) -> None:
    """Run the open sheet again from its setup page (Change settings → Run)."""
    sh.back.click()
    pump(0.05)
    sh.start()
    assert wait(lambda: sh.job is None, 240)
    pump(0.1)


def test_p4_5_an_articulated_model_shows_both_approaches(win, stub, monkeypatch):
    from ajslice.gui import optimizer as O
    from ajslice.optimize.contracts import Candidate, Metrics, OpReport
    sliced_mushroom(win)
    prof = win.settings.state().prof
    j, s = link_pair_candidate(prof), link_pair_candidate(prof, fused=True)
    other = Candidate(name="Hollow support only", intent="preserve", ops=[OpReport(op="widen_below")], stack=j.stack,
                      metrics=j.metrics, result=j.result, mesh=j.mesh)
    # 1. ranked [other, solid, jointed]: both halves of the pair come first, side by side, in their rank order
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [other, s, j])
    sh = run_sheet(win)
    titles = [p.title.text() for p in sh.panes[1:]]
    assert titles == ["A · Solid body (links fused)", "B · Jointed (1 of 1 link move)", "C · Hollow support only"]
    assert sh.panes[3].property("best") == "true" and sh.panes[1].property("best") == "false"   # rank kept
    assert not sh.missing_panes
    # 2. the solid body held back by the 0-FAIL gate: said, beside the jointed one — never silently missing
    bad = link_pair_candidate(prof, fused=True)
    bad.metrics = Metrics(**{**vars(bad.metrics), "fail_layers": 4})
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [j, bad])
    rerun(sh)
    assert [p.title.text() for p in sh.panes[1:]] == ["A · Jointed (1 of 1 link move)"]
    assert len(sh.missing_panes) == 1 and sh.missing_panes[0].kind == "solid"
    assert "4 failing layers" in sh.missing_panes[0].why
    assert sh.grid.indexOf(sh.missing_panes[0]) >= 0
    r, c, _rs, _cs = sh.grid.getItemPosition(sh.grid.indexOf(sh.missing_panes[0]))
    assert r == 0                                            # first row, next to its partner
    # 3. today's master: the run returned only the jointed one — the solid body is named with why
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [j])
    rerun(sh)
    assert [mp.kind for mp in sh.missing_panes] == ["solid"]
    assert "no solid-body version" in sh.missing_panes[0].why
    # Qt-free: the order helper on its own
    order, pair, missing = O.pair_order([other, j], [], None)
    assert order[0] is j and pair == (j, None) and [k for k, _ in missing] == ["solid"]
    assert O.pair_order([other], [], None)[2] == []         # not articulated: nothing said


def test_v11_gui2_demos_are_registered():
    from ajslice.gui.demo import DEMOS
    assert {"lattice_ps", "lattice_truss", "lattice_cellular", "lattice_limit", "lattice_long", "lattice_busy",
            "lattice_watch", "electrode", "electrode_ink"} <= set(DEMOS)


# --------------------------------------------------------------------------- #
# Part 3 — Calibrate from images (the calib_images; its SYNTHETIC images only)
# --------------------------------------------------------------------------- #
def calib_sheet(win, names):
    from ajslice.gui import demo as DM
    sh = win.open_calib_images()
    sh.set_design("synthetic", fm=DM.synthetic_feature_map(), label_text="SYNTHETIC test design")
    sh.add_images([DM.SYNTH_IMAGES / n for n in names])
    pump(0.05)
    return sh


def lines_measured(win, sh=None):
    """The synthetic lines: two clicks on the scale bar + its typed label, two anchors placed by clicks, measured."""
    from ajslice.gui import demo as DM
    sh = sh or calib_sheet(win, ["SYNTH_lines_1p75um.png"])
    e = sh.entry("SYNTH_lines_1p75um.png")
    sh.select(e)
    tr = DM.synth_truth(e.name)
    (x0, y), (x1, _y) = sh.ci.find_scale_bar(e.image)
    sh.b_bar.setChecked(True)
    assert sh.canvas.mode == "bar"
    sh._canvas_clicked(x0 + 2.0, y - 1.0)                       # roughly on the ends: V snaps to the bar
    sh._canvas_clicked(x1 - 2.0, y + 1.0)
    assert sh.canvas.mode is None and e.bar["p0"] and e.bar["p1"]
    sh.bar_len.setValue(None)
    sh.bar_len._on_edit(str(tr["bar_um"]))                     # the label, typed (no OCR)
    for pt in ("L1:start", "L3:end"):
        sh.anchor_pt.setCurrentIndex(sh.anchor_pt.findData(pt))
        sh.b_anchor.setChecked(True)
        sh._canvas_clicked(*tr["anchors"][pt])
    assert [a["design"] for a in e.anchors] == ["L1:start", "L3:end"]
    sh.measure(e, wait=True)
    return sh, e, tr


def test_calib_proposal_stays_proposed_until_confirmed_and_corrections_are_kept(win):
    from ajslice.gui import calib_page as CP
    sh = calib_sheet(win, ["SYNTH_lines_1p75um.png", "SYNTH_side_pillars.png"])
    lines, side = sh.entry("SYNTH_lines_1p75um.png"), sh.entry("SYNTH_side_pillars.png")
    assert lines.proposal is not None and lines.view == "top" and lines.rows == ["L"]
    assert lines.features == ["L1", "L2", "L3"] and lines.state() == "proposed"
    sh.select(lines)
    assert sh.what_tag.text() == "proposed" and sh.b_confirm.isEnabled()
    assert "proposed" in sh.list.item(0).text()
    # the user corrects the side view's features: kept with what was proposed; the view is still the classifier's
    sh.select(side)
    sh.assign(side, features=["P25", "P100"])
    assert side.corrections[-1]["field"] == "features" and side.corrections[-1]["proposed"] == ["P25", "P50", "P100"]
    assert side.corrections[-1]["set"] == ["P25", "P100"] and side.state() == "proposed"
    assert CP.spec_for(side, sh.fm)["features"] == ["P25", "P100"]
    side.confirm()
    assert side.state() == "confirmed"
    sh._refresh_panel()
    assert sh.what_tag.text() == "yours"
    rec = side.assignment_record()
    assert rec["state"] == "confirmed" and rec["proposal"]["view"] == "side" and len(rec["corrections"]) >= 3
    # rows alone restrict the features (an id's first letter is its row)
    e2 = CP.ImageEntry(path=lines.path, image=lines.image, rows=["L"])
    assert CP.features_for(e2, sh.fm) == ["L1", "L2", "L3"]
    assert "absolute" not in " ".join(t for _k, t in CP.VIEW_ITEMS + [(k, t) for k, t, *_ in CP.SCALE_ITEMS]).lower()


def test_calib_two_clicks_on_the_bar_anchors_and_the_review_table(win):
    sh, e, tr = lines_measured(win)
    spec = __import__("ajslice.gui.calib_page", fromlist=["x"]).spec_for(e, sh.fm)
    assert spec["scale"]["bar"]["length_um"] == tr["bar_um"] and spec["scale"]["bar"]["p0"] and e.scale_mode == "bar"
    res = e.result
    # 2026-12-11 (1.9): three lines register against the design, so their design pitch is the scale in every mode
    # (was: the bar, in the bar mode); the bar is the cross-check, with the difference shown
    assert res.scale.source == "pitch" and res.scale.um_per_px == pytest.approx(tr["um_per_px"], rel=0.01)
    assert res.scale_check["check"] == "bar" and abs(res.scale_check["diff_pct"]) < 3.0
    w = {m.feature_id: m.value for m in res.measurements if m.measure == "width"}
    for fid, truth in zip(("L1", "L2", "L3"), tr["widths_um"]):
        assert abs(w[fid] - truth) <= 2.0, (fid, w[fid], truth)
    assert sh.table.rowCount() == len(res.measurements)
    heads = [sh.table.horizontalHeaderItem(i).text() for i in range(sh.table.columnCount())]
    assert heads[:7] == ["Use", "Feature", "Measure", "Value", "Unit", "Confidence", "Method"]
    r0 = [sh.table.item(0, c).text() for c in range(1, 7)]
    assert r0[0] == "L1" and r0[1] == "width" and r0[5].startswith("half-depth")
    assert sh.canvas.overlays and any(k == "line" for k, *_ in sh.canvas.marks)       # the bar on the canvas


def test_calib_below_half_is_unticked_edits_and_untick_reach_the_sheet(win, tmp_path):
    import csv
    import hashlib
    import io
    import json
    from ajslice.gui import calib_page as CP
    sh, e, tr = lines_measured(win)
    raw = e.path.read_bytes()
    before = (hashlib.sha256(raw).hexdigest(), e.path.stat().st_mtime_ns)
    ms = {(m.feature_id, m.measure): m for m in e.result.measurements}
    ms[("L1", "length")].confidence = 0.3                      # a low-confidence reading (synthetic manipulation)
    sh.refresh_table()
    row = next(i for i, (_e, m) in enumerate(sh._row_m) if (m.feature_id, m.measure) == ("L1", "length"))
    assert sh.table.item(row, 0).checkState() == Qt.CheckState.Unchecked and sh.table.item(row, 3).text() != "—"
    # type a value for L2's width, untick L3's width
    r2 = next(i for i, (_e, m) in enumerate(sh._row_m) if (m.feature_id, m.measure) == ("L2", "width"))
    sh.table.item(r2, 3).setText("60")
    r3 = next(i for i, (_e, m) in enumerate(sh._row_m) if (m.feature_id, m.measure) == ("L3", "width"))
    sh.table.item(r3, 0).setCheckState(Qt.CheckState.Unchecked)
    assert ms[("L2", "width")].edited_value == 60.0 and ms[("L2", "width")].accepted is True
    assert ms[("L3", "width")].accepted is False
    out = tmp_path / "processed"
    res = sh.write_to(out)
    assert res is not None and (out / "measurements.csv").is_file() and (out / "provenance.json").is_file()
    assert (out / "overlays" / "SYNTH_lines_1p75um_overlay.png").is_file()
    rows = list(csv.DictReader(io.StringIO((out / "measurements.csv").read_text(encoding="utf-8"))))
    by = {(r["feature_id"], r["measure"]): r for r in rows}
    assert float(by[("L2", "width")]["measured"]) == 60.0 and "edited in review" in by[("L2", "width")]["notes"]
    assert by[("L3", "width")]["measured"] == "" and by[("L3", "width")]["accepted"] == "no"
    assert float(by[("L1", "width")]["measured"]) == pytest.approx(ms[("L1", "width")].value)
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    img = prov["images"][0]
    assert img["sha256"] == before[0] and img["assignment"]["state"] == "proposed"
    assert "still proposed" in prov["image_assignments"]
    assert {(x["feature_id"], x["measure"]) for x in img["review_edits"]} == {("L2", "width"), ("L3", "width")}
    assert img["spec"]["scale"]["bar"]["length_um"] == tr["bar_um"]
    assert (hashlib.sha256(e.path.read_bytes()).hexdigest(), e.path.stat().st_mtime_ns) == before   # raw untouched
    # a re-measure keeps the review edits
    sh.measure(e, wait=True)
    m2 = {(m.feature_id, m.measure): m for m in e.result.measurements}
    assert m2[("L2", "width")].edited_value == 60.0 and m2[("L3", "width")].accepted is False
    assert CP.parse_value("yes", "yes/no") is True and CP.parse_value("57.5", "µm") == 57.5


def test_calib_never_writes_into_the_image_folder(win, tmp_path):
    import shutil
    from ajslice.gui import demo as DM
    imgs = tmp_path / "raw_images"
    imgs.mkdir()
    shutil.copy(DM.SYNTH_IMAGES / "SYNTH_lines_1p75um.png", imgs / "SYNTH_lines_1p75um.png")
    sh = win.open_calib_images()
    sh.set_design("synthetic", fm=DM.synthetic_feature_map())
    sh.add_images([imgs / "SYNTH_lines_1p75um.png"])
    sh, e, _tr = lines_measured(win, sh)
    for bad in (imgs, imgs / "out"):
        assert sh.write_to(bad) is None
        assert sh.out_banner.isVisible() and "image folder" in sh.out_banner._text.text()
    assert sorted(p.name for p in imgs.rglob("*")) == ["SYNTH_lines_1p75um.png"]
    ok = sh.write_to(tmp_path / "processed")
    assert ok is not None
    asked = []
    sh._ask = lambda t, txt, ch: (asked.append(t), "cancel")[1]
    assert sh.write_to(tmp_path / "processed") is None and asked      # an existing sheet: asked, kept


def test_calib_height_map_draws_the_substrate_ring_and_labels_heights(win, tmp_path):
    import csv
    import io
    from ajslice.gui import calib_page as CP
    from ajslice.gui import demo as DM
    sh = calib_sheet(win, ["SYNTH_heightmap_pad10.png"])
    e = sh.entry("SYNTH_heightmap_pad10.png")
    tr = DM.synth_truth(e.name)
    assert e.view == "height_map" and e.features == []          # the classifier names no feature: the user sets it
    sh.select(e)
    sh.assign(e, features=["D8"])
    sh.measure(e, wait=True)
    assert e.result is None and "colour bar" in e.error         # the labels are typed first (no OCR)
    sh.z_lo._on_edit(str(tr["z_range_um"][0]))
    sh.z_hi._on_edit(str(tr["z_range_um"][1]))
    assert e.z_range == tuple(tr["z_range_um"])
    sh.add_anchor(e, "D8", tr["pad_centre_px"])
    sh.measure(e, wait=True)
    th = next(m for m in e.result.measurements if m.measure == "thickness")
    assert abs(th.value - tr["pad_um"]) <= 0.5
    assert CP.measure_text(th) == f"thickness — {CP.HEIGHT_BASIS}"
    assert e.rings and e.rings[0].polylines and all(c == CP.RING_COLOUR for _p, c, _l in e.rings[0].polylines)
    ring_pts = np.array(e.rings[0].polylines[0][0])
    d = np.hypot(ring_pts[:, 0] - tr["pad_centre_px"][0], ring_pts[:, 1] - tr["pad_centre_px"][1])
    assert d.min() > tr["pad_r_px"]                              # the ring lies outside the pad, on the substrate
    assert any(ov is e.rings[0] for ov in sh.canvas.overlays)
    texts = [sh.table.item(r, 2).text() for r in range(sh.table.rowCount())]
    assert f"thickness — {CP.HEIGHT_BASIS}" in texts
    assert sh.sec_hm.isVisibleTo(sh) and not sh.bar_w.isVisibleTo(sh)
    out = tmp_path / "hm"
    assert sh.write_to(out) is not None
    rows = list(csv.DictReader(io.StringIO((out / "measurements.csv").read_text(encoding="utf-8"))))
    r = next(x for x in rows if x["feature_id"] == "D8" and x["measure"] == "thickness")
    assert r["notes"].startswith(CP.HEIGHT_BASIS)
    import json
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["images"][0]["substrate_rings_drawn"] == 1 and "never the Keyence's absolute z" in \
        prov["images"][0]["heights"]


def test_calib_fit_this_sheet_runs_calibrate_fit_and_hands_it_to_the_coupon_card(win, tmp_path):
    sh, e, _tr = lines_measured(win)
    assert not sh.b_fit.isEnabled()
    assert sh.write_to(tmp_path / "fit") is not None and sh.b_fit.isEnabled()
    lines, err = sh.fit_written()
    assert err is None and any("printed line width (single lines): 5" in ln for ln in lines), lines
    assert sh.fit_box.isVisible()
    sh._use_fit()
    pump(0.1)
    sc = win.struct_card
    assert win.source == "param" and sc.current_kind() == "coupon" and sc.fit_result() is not None
    assert not sh.isVisible()


def test_calib_opens_from_the_coupon_card_and_the_menu(win):
    win.set_source("param")
    win.struct_card.kind.set_current("coupon", emit=True)
    pump(0.05)
    assert win.struct_card.b_images.isEnabled()
    win.struct_card.b_images.click()
    pump(0.05)
    sh = win._calib_sheet
    assert sh.isVisible() and sh.fm is not None and sh.fm.kind == "coupon" and sh.design.currentData() == "auto"
    sh.close_sheet()
    win.a_calib_images.trigger()
    pump(0.05)
    assert sh.isVisible()


def test_v11_gui2_calib_demos_are_registered():
    from ajslice.gui.demo import DEMOS
    assert {"calib_lines", "calib_heightmap"} <= set(DEMOS)
