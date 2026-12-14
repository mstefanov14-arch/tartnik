"""
v1.1 fix round 2,: the defects 1, 6, 9–13 and
15 and its UI notes 1b, 1c and 3.
* §1 — an STL whose header says ajslice exported it opens at its OWN size (×1, its own height) with a plain line; the
  size suggestion is shown but never applied by itself; a plain STL keeps the suggestion.
* §2 — honest wording: the Jointed output never says "rigid-fused" / "fracture" / "LFP" on preset 300; no "—"
  placeholder and no unchanged "a → a" in What changed; "Not offered" said once; FAIL codes in plain words; every design
  made is counted (failed AND closed); the missing half's pane says it was TRIED and offers only a computed way on.
* §3 — the design elements (windows, doors, holes, bores) on the pane itself, short, with their numbers.
* §4 — the Solid / max infill intent lists the Solid body first; a changed design is never named "No change".
* §5 — the no-candidate page draws every wrapped line in full, names the real cause when every chain stopped for time
  (and offers *Run it without the time limit* there too), and its *Try N µm tall* leads to the height the reason names.
SYNTHETIC inputs only: shapes built here, the committed synthetic fixtures and the contract stub optimizer.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import re
import types
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("PySide6")

import trimesh  # noqa: E402
from shapely.geometry import box  # noqa: E402

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize.contracts import Candidate, Metrics, OpReport, Reason, SectionStack  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402
from ajslice.ui import plain as P  # noqa: E402

from .test_gui_app import load, pump, qapp, settle, slice_and_wait, wait, win  # noqa: E402,F401
from .test_v10_gui_optimizer import run_sheet, sliced_mushroom, stub  # noqa: E402,F401
from .test_v11_gui import link_pair_candidate  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OPT_SYN = REPO / "fixtures" / "optimizer" / "synthetic"


def app_profile() -> ProcessProfile:
    """The app profile: preset 300, droplet 30 µm, layer 2 µm, critical 40°."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def lfp() -> ProcessProfile:
    return ProcessProfile.from_nozzle("300-LFP")


def metrics(**kw) -> Metrics:
    base = dict(volume_iou=0.9, silhouette_iou={"top": 0.9, "front": 0.9, "side": 0.9}, mean_dist_um=1.0,
                max_dist_um=2.0, volume_ratio=1.1, added_mm3=0.001, removed_mm3=0.0, elements={}, fail_layers=0)
    base.update(kw)
    return Metrics(**base)


def block_stack(n: int = 10, meta=None) -> SectionStack:
    return SectionStack(sections=[box(-0.1, -0.1, 0.1, 0.1)] * n, z_mm=[(k + 0.5) * 0.002 for k in range(n)],
                        layer_height_mm=0.002, name="T", meta=dict(meta or {}))


# --------------------------------------------------------------------------- #
# §1 — a reopened design opens at its own size
# --------------------------------------------------------------------------- #
def _block_stl(path: Path, *, design: bool) -> Path:
    """A 120 × 20 × 60 µm block (30 layers; 20 µm is under the 30 µm min trace, so its suggestion is a larger size) —
    with the ajslice design header, or plain.  v1.3 (dated edit): was 120 × 90 × 60 µm, whose
    suggestion was larger only because of the 50-layer floor, which is gone (it now prints as loaded: ×1)."""
    from ajslice.optimize.stack import design_header, stl_bytes
    m = trimesh.creation.box(extents=(0.12, 0.02, 0.06))
    m.apply_translation((0.0, 0.0, 0.03))
    path.write_bytes(stl_bytes(m, design_header("T_block_opt1") if design else ""))
    return path


def test_a_reopened_design_opens_at_its_own_size_and_a_plain_stl_keeps_the_suggestion(win, tmp_path):
    win.settings.confirm.setChecked(True)
    win.settings.set_nozzle(300)
    win.settings.set_values({"critical_angle_deg": 40.0, "arc_diameter_um": 30.0, "layer_height_um": 2.0})
    # a plain STL: 2026-12-12 (1.9, row B2): it keeps its size as loaded; the suggestion is a read-only estimate.
    # Was: the suggestion became the size (size_src "suggestion")
    load(win, _block_stl(tmp_path / "plain_block.stl", design=False))
    mc = win.model_card
    assert not getattr(win.model, "design", None)
    sug = mc.suggestion()
    assert sug.get("scale") and abs(float(sug["scale"]) - 1.0) > 0.05, sug        # (the suggestion is not ×1 here)
    assert mc.size_src == "loaded" and not mc.from_suggestion() and not mc.design_line.isVisible()
    # an ajslice design: ×1, its own 60 µm, a plain line — the suggestion is shown, never applied by itself
    load(win, _block_stl(tmp_path / "T_block_opt1.stl", design=True))
    assert win.model.design and win.model.design["name"] == "T_block_opt1"
    assert mc.size_src == "height" and not mc.from_suggestion()
    assert mc.height.value() == pytest.approx(60.0, abs=0.01)
    assert mc.design_line.isVisible() and "opened at its own size, 60 µm (×1)" in mc.design_line.text()
    # 2026-12-12 (1.9, row B2): the estimate is shown read only; the card has no *Use the suggestion*. Was: the
    # button was offered and enabled
    assert mc.suggestion().get("scale") and not hasattr(mc, "use_sugg")
    assert mc.sugg._text.text().startswith("<b>Tartnik estimate:</b>")
    size = mc.size_choice(win.settings.state().prof)
    assert size.height_mm == pytest.approx(0.06) and not size.from_sugg
    slice_and_wait(win)
    assert int(win.ps.plan.n_layers) == 30                                       # 60 µm / 2 µm: the design's own
    # a later edit keeps the line true.  2026-12-12 (1.9, row B2): the edit is a typed size (no *Use the
    # suggestion* any more); the size is the user's. Was: mc._use_suggestion() and from_suggestion()
    mc.height.setValue(80.0)
    mc._typed("height")
    settle(win)
    assert mc.size_src == "height" and "made at 60 µm (×1, its own size)" in mc.design_line.text()


# --------------------------------------------------------------------------- #
# §2 — honest wording
# --------------------------------------------------------------------------- #
def test_the_jointed_output_says_fused_fracture_and_lfp_only_where_they_belong():
    """G5 on the synthetic link pair at 200 µm, preset 300: its summary, warnings AND details (the
    summary said "rigid-fused (LFP, may fracture)")."""
    from ajslice.optimize.joints import articulate_chevron, material_note, material_text
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(trimesh.load(str(OPT_SYN / "SYNTH_link_pair.stl")), app_profile(), target_height_mm=0.2,
                         max_width_mm=8.0, name="link")
    r300 = articulate_chevron(st, app_profile(), material="ceramic")[1]
    said = [r300.summary, *r300.warnings, *r300.details]
    assert r300.summary.startswith("Jointed"), r300.summary
    assert not any(re.search(r"rigid-fused|\bLFP\b|fracture", s) for s in said), said
    # 2026-12-13 (1.9): the ink is named as the preset names it, never "ceramic" for the brittle-ink margins
    assert "the ink of preset 300: wider gap, thicker struts" in r300.summary
    assert not any("ceramic" in s for s in said), said
    assert "LFP ink" in material_text("ceramic", lfp()) and "LFP" in material_note("ceramic", lfp())   # on LFP only
    assert not re.search(r"LFP|fracture", material_note("ceramic", app_profile()))


def test_what_changed_has_no_placeholder_and_no_unchanged_pair():
    from ajslice.gui import optimizer as O
    assert P.honest_text("struts — → ≥ — µm (measured min — µm); holes — → — µm (min — µm)") == ""
    assert P.honest_text("outline kept exactly; a solid border of — µm") == "outline kept exactly"
    assert P.honest_text("symmetry order 1 → 1") == ""
    assert P.honest_text("thin strokes drawn at one line (8 → 8 openings)") == \
        "thin strokes drawn at one line (8 openings, unchanged)"
    for keep in ("Rim: 48 scallops → 18 larger ones", "Low-poly body: stopped — over the memory budget (+1306 MB)",
                 "Bore near (-50, 0) µm, layers 193–249: 31 → 34 µm across"):
        assert P.honest_text(keep) == keep
    f2 = OpReport(op="lattice_coarsen", summary="Free-form pattern kept: gaps opened to 88 µm, thin strokes drawn at "
                                                "one line (8 → 8 openings)",
                  details=["struts — → ≥ — µm (measured min — µm); holes — → — µm (min — µm)",
                           "outline kept exactly; a solid border of — µm", "symmetry order 1 → 1"],
                  elements_before={"holes": 8, "symmetry": 1, "cell_um": 52.5},
                  elements_after={"holes": 8, "symmetry": 1, "cell_um": 52.5})
    f3 = OpReport(op="thicken_strokes", summary="5 thin stroke(s) redrawn at one printed line (55 µm)",
                  elements_before={"thin_strokes": 5}, elements_after={"thin_strokes": 0, "strokes_redrawn": 5})
    r = O.changes_rationale(types.SimpleNamespace(ops=[f2, f3]))
    blob = " | ".join([v for _k, v in r.rows] + r.bullets)
    assert "—" not in blob and "52.5 → 52.5" not in blob and "1 → 1" not in blob and "8 → 8" not in blob, blob
    assert "outline kept exactly" in r.bullets and "Kept: holes 8, cell size 52.5 µm." in r.bullets, r.bullets
    assert "Changed: thin strokes 5 → 0, strokes redrawn 5." in r.bullets, r.bullets


def test_why_texts_say_the_cause_in_plain_words_and_count_every_design():
    from ajslice.optimize import candidates as C
    assert C.fail_words(["ANGLE"], 1) == "a thin pillar leans too far"
    assert C.fail_words(["ANGLE", "SUPPORT"], 5) == ("thin pillars lean too far and parts of the shape stick out too "
                                                     "far over the layers below")
    failed = ("it still fails on 2 layers after 4 repair rounds (thin pillars lean too far at layers 138–139); the "
              "support there would have to close the gap to another body or an opening, which a repair never does")
    shut = ("it closes the side opening at layers 138–164 (94 µm wide) (65 % open in the original's print, 6 % in "
            "this one)")
    why, sug = C.no_candidate_reason(None, {"fail_layers": 33}, [("a", failed)] * 3, [], "preserve", False,
                                     size_um=590.0, wording="app", closed=[("b", shut)] * 3)
    assert "6 designs were made — 3 still failed after repair (" + failed + "), and 3 closed an element" in why, why
    assert "ANGLE" not in why and "design(s)" not in why and "layer(s)" not in why
    assert C.named_height_um(why) == 590.0 and "a larger size (about 590 µm tall)" in sug
    assert C._reason_key([("a", failed)], []).startswith("thin pillars lean too far at layers 138–139")
    # the old count said "3 design(s) … each still failed" and left the 3 closed ones out
    why1, _ = C.no_candidate_reason(None, {"fail_layers": 3}, [("a", failed)], [], "solid", False)
    assert why1.startswith("No redesign prints without failing layers at this size: 1 design was made, but it still "
                           "failed after repair")


def test_every_chain_stopped_for_time_says_so_and_offers_no_time_limit():
    from ajslice.optimize import candidates as C
    stops = [{"output": o, "chain": c, "reason": "time", "seconds": 0.6, "budget_s": 0.5, "text": f"{c}: stopped"}
             for o, c in (("jointed", "Chevron joints"), ("solid_body", "Low-poly body"), (None, C.LAST_RESORT))]
    why, sug = C.no_candidate_reason(None, {"fail_layers": 9}, [], ["x: stopped — over its time budget"], "preserve",
                                     False, wording="app", stopped=stops, removal_helps=False, other_helps=False)
    assert why.startswith("No redesign finished within the time budget at this size: the jointed version, the solid "
                          "body and the support were stopped by the time budget (0.5 s of CPU time)."), why
    assert "larger size" not in why and sug == [C.UNLIMITED_APP]
    assert "(--no-time-limit)" in C.cli_text(why) and "button" not in C.cli_text(why)
    mem = [dict(stops[0], reason="memory")]
    why_m, sug_m = C.no_candidate_reason(None, {"fail_layers": 9}, [], [], "preserve", False, wording="app",
                                         stopped=mem, removal_helps=False, other_helps=False)
    assert "memory budget" in why_m and "larger size" not in why_m and not sug_m


def test_the_cli_has_a_no_time_limit_flag(monkeypatch, tmp_path):
    from ajslice import cli
    from ajslice.optimize import candidates as C
    seen = {}

    def fake(mesh, prof, **kw):
        seen.update(kw)
        return C.Candidates([], why="x", suggestions=[])
    monkeypatch.setattr(C, "optimize", fake)
    rc = cli.main(["optimize", str(OPT_SYN / "SYNTH_mushroom.stl"), "--intent", "solid", "--no-time-limit",
                   "--out", str(tmp_path / "o")])
    assert rc == 1 and "chain_budget_s" in seen and seen["chain_budget_s"] is None
    seen.clear()
    cli.main(["optimize", str(OPT_SYN / "SYNTH_mushroom.stl"), "--intent", "solid", "--out", str(tmp_path / "p")])
    assert "chain_budget_s" not in seen


def test_the_missing_half_is_said_once_and_offers_only_a_computed_way(qapp):
    from ajslice.gui import optimizer as O
    run = types.SimpleNamespace(notes=[], skipped=[{
        "output": "solid_body", "chain": "Low-poly body", "reason": "fails", "seconds": 40.0, "budget_s": 600.0,
        "text": "Low-poly body: not offered — it still fails on 1 layer after 4 repair rounds (a thin pillar leans "
                "too far at layer 9)", "height_um": 640.0}])
    why = O.missing_reason("solid", [], run)
    assert why == "Not offered: it still fails on 1 layer after 4 repair rounds (a thin pillar leans too far at layer 9)"
    mem = types.SimpleNamespace(notes=[], skipped=[{"output": "solid_body", "chain": "Low-poly body", "reason": "memory",
                                                    "text": "Low-poly body: stopped — over the memory budget (+1306 MB "
                                                            "> 1300 MB for this chain)"}])
    assert O.missing_reason("solid", [], mem) == "Stopped — over the memory budget (+1306 MB > 1300 MB for this chain)"
    mp = O.MissingPane("solid", why, height_um=640.0, other_profiles=["300-LFP · droplet 30 µm · critical 55°"])
    assert "always tried both ways" in mp.lead.text() and "here the solid body could not be made" in mp.lead.text()
    assert "always gets both" not in " ".join(w.text() for w in mp.findChildren(type(mp.lead)))
    # v1.3 (2026-11-06): an untested height is "Test it", said as an estimate (was "Try 640 µm tall")
    assert mp.try_btn is not None and mp.try_btn.text() == "Test it"
    assert "about 640 µm tall — estimate, not tested" in mp.way.text() and "On 300-LFP" in mp.way.text()
    got = []
    mp.tryHeightRequested.connect(got.append)
    mp.try_btn.click()
    assert got == [640.0]
    bare = O.MissingPane("solid", why)                                          # nothing computed: nothing promised
    assert bare.try_btn is None and bare.way is None


# --------------------------------------------------------------------------- #
# §3 — the design elements on the pane
# --------------------------------------------------------------------------- #
def _judged() -> list:
    def j(kind, status, k0, k1, sp, p0, **kw):
        d = {"kind": kind, "status": status, "k0": k0, "k1": k1, "share_design": 0.9, "share_print": sp,
             "share_original_print": p0, "width_um": 90.0, "where_um": [0.0, 0.0], "roofed": status == "roofed",
             "stays_open_at_um": None, "text": f"{kind} {status} sentence"}
        d.update(kw)
        return d
    return ([j("front", "kept", 67, 165, 0.67, 0.83), j("side", "narrower", 138, 164, 0.16, 0.65),
             j("bore", "kept", 193, 249, 0.95, 0.0), j("hole", "too_small", 25, 63, 0.0, 0.0, stays_open_at_um=830.0)]
            + [j("hole", "roofed", 0, 1, 0.0, 0.9) for _ in range(8)])


def test_element_lines_say_what_happened_to_each_window_door_and_bore():
    from ajslice.gui import optimizer as O
    c = types.SimpleNamespace(stack=block_stack(meta={"elements_judged": _judged()}))
    lines, more = O.element_lines(c)
    texts = [t for _s, t, _tip in lines]
    assert texts[0] == "Side opening, layers 138–164: narrower, 16 % open in print (65 % before)", texts
    assert "Bore, layers 193–249: opened, 95 % open in print (0 % before)" in texts
    assert "Front opening, layers 67–165: kept, 67 % open in print (83 % before)" in texts
    assert any(t.startswith("Hole, layers 25–63: prints closed, too small at this size (open at about 830 µm")
               for t in texts)
    assert any(t.startswith("8 hollows under flat ceilings: filled") for t in texts) and more == 0
    assert dict((t, s) for s, t, _ in lines)[texts[0]] == "warn"
    assert O.element_lines(types.SimpleNamespace(stack=block_stack())) == ([], 0)


def test_the_pane_shows_the_element_lines(win, stub, monkeypatch):
    from ajslice.gui.widgets import StatusLine
    sliced_mushroom(win)
    prof = win.settings.state().prof
    c = link_pair_candidate(prof)
    c.stack.meta["elements_judged"] = _judged()
    monkeypatch.setattr(stub, "optimize", lambda source, profile, **kw: [c])
    sh = run_sheet(win)
    pane = sh.panes[1]
    texts = [w.text() for w in pane.element_rows]
    assert texts and texts[0].startswith("Side opening, layers 138–164: narrower, 16 % open in print"), texts
    assert all(w.isVisibleTo(pane) for w in pane.element_rows)
    assert len(pane.element_rows) <= 6
    assert any(t.startswith("Printable:") for t in (w.text() for w in pane.findChildren(StatusLine)))


# --------------------------------------------------------------------------- #
# §4 — order and names
# --------------------------------------------------------------------------- #
def test_the_solid_intent_lists_the_solid_body_first_and_preserve_the_jointed_one():
    from ajslice.optimize.candidates import _pick, _rank_key

    def cand(op, intent, bodies):
        return Candidate(name=op, intent=intent, ops=[OpReport(op=op)], stack=block_stack(),
                         metrics=metrics(elements={"bodies": (2, bodies)}))
    for intent, first in (("solid", "lowpoly_rigid"), ("preserve", "articulate_chevron")):
        cs = [cand("articulate_chevron", intent, 2), cand("lowpoly_rigid", intent, 1)]
        ranked = _pick(sorted(cs, key=_rank_key), 3, articulated=True)
        assert [c.ops[0].op for c in ranked][0] == first, (intent, [c.name for c in ranked])
    # a one-body design in the solid intent is ranked as before (no G4 there)
    a = Candidate(name="a", intent="solid", ops=[OpReport(op="widen_below")], stack=block_stack(),
                  metrics=metrics(volume_iou=0.8))
    b = Candidate(name="b", intent="solid", ops=[OpReport(op="widen_below")], stack=block_stack(),
                  metrics=metrics(volume_iou=0.9))
    assert sorted([a, b], key=_rank_key)[0] is b


def test_a_changed_design_is_named_after_what_changed():
    from ajslice.optimize.candidates import candidate_name
    bore = OpReport(op="widen_bores", params={"bores": 1}, added_mm3=0.0015)
    minor = OpReport(op="widen_below", params={"mode": "solid", "angle_deg": 40.0, "added_ratio": 0.004})
    rep = OpReport(op="repair", added_mm3=0.0002)
    assert candidate_name([bore, minor], app_profile()) == "Bore opened + support"
    assert candidate_name([bore, minor, rep], app_profile()) == "Bore opened + support"
    assert candidate_name([OpReport(op="widen_bores", params={"bores": 2})], app_profile()) == "2 bores opened"
    assert candidate_name([minor, rep], app_profile()) == "Support"
    big = OpReport(op="widen_below", params={"mode": "solid", "angle_deg": 40.0, "added_ratio": 0.12})
    assert candidate_name([bore, big, rep], app_profile()) == "Solid support"             # the bore stays in What changed
    assert candidate_name([], app_profile()) == "No change"                              # only when nothing changed


# --------------------------------------------------------------------------- #
# §5 — the no-candidate page
# --------------------------------------------------------------------------- #
def test_a_wrap_label_is_as_tall_as_its_text_under_a_maximum_width(qapp):
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    from ajslice.gui.widgets import WrapLabel
    outer = QWidget()
    outer.resize(1400, 400)
    lay = QVBoxLayout(outer)
    inner = QWidget()
    inner.setMaximumWidth(420)
    il = QVBoxLayout(inner)
    w = WrapLabel("No redesign prints without failing layers at this size: 3 designs were made, but each still "
                  "failed after repair (it still fails on 2 layers after 4 repair rounds).")
    il.addWidget(w)
    lay.addWidget(inner)
    lay.addStretch(1)
    outer.show()
    pump(0.3)
    assert w.height() >= w.heightForWidth(w.width()) > 20
    outer.close()


def test_the_no_candidate_page_offers_the_height_the_reason_names(win, stub, monkeypatch):
    from ajslice.gui.optimizer import NoCandidate
    real = stub.optimize
    monkeypatch.setattr(stub, "optimize", lambda source, profile, *, chain_budget_s="auto", **kw: real(source, profile,
                                                                                                       **kw))
    sliced_mushroom(win)
    win.open_optimizer()
    sh = win._opt_sheet
    sh.height.setValue(500.0)
    why = ("No redesign prints at this size and keeps its design elements: 6 designs were made — 3 still failed after "
           "repair (it still fails on 2 layers after 4 repair rounds (thin pillars lean too far at layers 138–139)), "
           "and 3 closed an element the original prints (…). What could work: a larger size (about 590 µm tall) or "
           "the Solid / max infill intent.")
    run = types.SimpleNamespace(reasons=[why], notes=[why], suggestions=["a larger size (about 590 µm tall)"],
                                skipped=[], size_um=590.0)
    env = [Reason(code="ANGLE", k0=119, k1=132, severity="fail",
                  detail={"plain": "Layers 119–132: thin pillars lean over too far to stand."})]
    sh.show_no_candidate(NoCandidate(env, sh.params(), run=run))      # no DETAIL reason: the why's height decides
    # v1.3 (2026-11-06): an untested height is "Test it", said as an estimate (was "Try 590 µm tall")
    assert sh.empty_try.isVisible() and sh.empty_try.text() == "Test it"
    assert sh.empty_est.text() == "About 590 µm tall may print: estimate — not tested"
    assert not sh.empty_unlimited.isVisible()
    started = []
    sh.start = lambda **kw: started.append(sh.height.value())
    sh.empty_try.click()
    assert started == [590.0]
    # a run whose chains a time budget stopped: the real cause, and the unlimited run on this page too
    t = ("No redesign finished within the time budget at this size: the jointed version and the solid body were "
         "stopped by the time budget (0.5 s of CPU time). What could work: running it without the time limit (the "
         "\"Run it without the time limit\" button).")
    run2 = types.SimpleNamespace(reasons=[t], notes=[t], suggestions=[], size_um=None,
                                 skipped=[{"output": "jointed", "reason": "time", "text": "x"},
                                          {"output": "solid_body", "reason": "time", "text": "y"}])
    sh.show_no_candidate(NoCandidate(None, sh.params(), run=run2))
    assert sh.empty_unlimited.isVisibleTo(sh) and not sh.empty_try.isVisible()
    # v1.3 (2026-11-07), pinned wording changed: a title is ≤ 6 words. Was: "No redesign finished within the
    # time limit"
    assert sh.empty._title.text() == "No redesign within the time limit"


# --------------------------------------------------------------------------- #
# §6 — the inks: ONE table the user fills in
# --------------------------------------------------------------------------- #
from .test_v11_g4 import TEST_INK, _generate_pad, registry  # noqa: E402,F401


def test_the_ink_table_adds_edits_and_deletes_rows_and_its_values_reach_the_electrode_metrics(win, registry):
    from PySide6.QtWidgets import QLineEdit, QStyleOptionViewItem
    from ajslice.electrode import electrode_metrics
    from ajslice.gui import presets_page as PG
    inks_before = (registry / "inks.csv").read_bytes()
    win.records_settings.set_folder(str(registry))
    sh = win.open_presets("inks")
    assert sh.ink_table.rowCount() == 0 and win._g4_ink_ids() == []
    assert sh.ink_suggestions() == [TEST_INK, "TEST-INK-2-2026-11-02"]         # inks.csv: suggestions only
    i = sh.add_ink()                                                           # a new row, every cell empty
    assert i == 0 and sh.ink_table.rowCount() == 1
    opt = QStyleOptionViewItem()
    sh._ink_delegate.initStyleOption(opt, sh.ink_table.model().index(0, PG.INK_TABLE_COLUMNS.index("solids_fraction")))
    assert opt.text == "[MISSING]"                                             # never a typical value
    ed = sh._ink_delegate.createEditor(sh.ink_table, opt, sh.ink_table.model().index(0, 0))
    assert isinstance(ed, QLineEdit) and ed.completer() is not None
    assert ed.completer().model().stringList() == [TEST_INK, "TEST-INK-2-2026-11-02"]
    ed.deleteLater()
    assert sh.edit_cell(0, "ink_id", TEST_INK) and sh.edit_cell(TEST_INK, "name", "TEST ink A")
    assert sh.edit_cell(TEST_INK, "dried_density_g_cm3", "2.0") and sh.edit_cell(TEST_INK, "solids_fraction", "0.5")
    assert not sh.edit_cell(TEST_INK, "solids_fraction", "1.5")               # out of range: refused, kept
    assert sh.ink_table.item(0, PG.INK_TABLE_COLUMNS.index("solids_fraction")).text() == "0.5"
    assert "Not saved" in sh.ink_msg.text()
    assert sh.add_ink(TEST_INK) is None and "already a row" in sh.ink_msg.text()   # one row per ink_id
    j = sh.add_ink("TEST-INK-3")
    assert sh.ink_table.rowCount() == 2 and win._g4_ink_ids() == [TEST_INK, "TEST-INK-3"]
    sh.delete_ink(j)
    assert sh.ink_table.rowCount() == 1 and win._g4_ink_ids() == [TEST_INK]
    # the CSV in the app's data is the table, readable by any program
    # 2026-12-11 (1.9): the user's inks are kept as one versioned records file (ink_records.json, written atomically;
    # ledger row A4: ink records by class) — the table's CSV is what Export CSV writes, with the class and the process
    # preset after the notes (empty here: this row has neither yet).  Was: the app's data held the CSV itself.
    import csv as _csv
    import json as _json
    rows = list(_csv.DictReader(win.inks.to_csv().splitlines()))
    assert rows == [{"ink_id": TEST_INK, "name": "TEST ink A", "dried_density_g_cm3": "2", "solids_fraction": "0.5",
                     "active_fraction": "", "notes": "", "class": "", "preset": ""}]
    doc = _json.loads(win.inks.path.read_text(encoding="utf-8"))
    assert doc["schema"] == "ajslice.ink_records/1" and doc["inks"] == [
        {"ink_id": TEST_INK, "name": "TEST ink A", "class": None, "preset": None, "notes": "",
         "values": {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": None}}]
    assert PG.InkLibrary(win.inks.root).values(TEST_INK) == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5,
                                                             "active_fraction": None}
    # Use this ink → the header; its values reach the electrode metrics; an edit follows
    sh.use_ink(TEST_INK)
    sh.close_sheet()
    assert win.current_ink_id() == TEST_INK and win.ink_btn.text() == TEST_INK
    _generate_pad(win)
    card = win.inspector.electrode
    ink = win.settings.ink()
    assert ink["dried_density_g_cm3"] == 2.0 and ink["solids_fraction"] == 0.5
    ref = electrode_metrics(win.ps.plan, win.ps.plan.profile, ink=ink)
    assert wait(lambda: card.metrics is not None and card.metrics.get("areal_loading_mg_cm2") is not None, 60)
    assert card.metrics["areal_loading_mg_cm2"] == pytest.approx(ref["areal_loading_mg_cm2"])
    sh = win.open_presets("inks")
    assert sh.edit_cell(TEST_INK, "solids_fraction", "0.25")
    assert win.settings.ink()["solids_fraction"] == 0.25                      # the header's ink follows its row
    sh.delete_ink(TEST_INK)
    # v1.4 (/ R27, 2026-11-08), pinned wording changed: the chip says what it is. Was: == "No ink"
    assert win.current_ink_id() is None and win.ink_btn.text() == "Ink: none"
    assert (registry / "inks.csv").read_bytes() == inks_before                # never written
    assert sorted(p.name for p in registry.iterdir()) == ["inks.csv", "prints.csv"]


def test_the_ink_table_imports_and_exports_csv_and_refuses_a_bad_file(tmp_path, qapp):
    from ajslice.gui import presets_page as PG
    lib = PG.InkLibrary(tmp_path / "data")
    lib.add_row("TEST-A", dried_density_g_cm3="2.5")
    good = tmp_path / "in.csv"
    good.write_text("ink_id,solids_fraction,notes,extra\nTEST-A,0.4,a note,x\nTEST-B,,,\n", encoding="utf-8")
    assert lib.import_csv(good) == (1, 1)
    assert lib.values("TEST-A") == {"dried_density_g_cm3": 2.5, "solids_fraction": 0.4, "active_fraction": None}
    assert lib.ink_ids() == ["TEST-A", "TEST-B"] and lib.values("TEST-B")["solids_fraction"] is None
    bad = tmp_path / "bad.csv"
    bad.write_text("ink_id,dried_density_g_cm3\nTEST-C,heavy\n", encoding="utf-8")
    before = lib.path.read_bytes()
    with pytest.raises(PG.PresetError, match="line 2: dried_density_g_cm3: must be a number"):
        lib.import_csv(bad)
    assert lib.path.read_bytes() == before and lib.ink_ids() == ["TEST-A", "TEST-B"]   # nothing written
    out = lib.export_csv(tmp_path / "out.csv")
    assert out.read_text(encoding="utf-8").splitlines()[0] == ",".join(PG.INK_TABLE_COLUMNS)
    again = PG.InkLibrary(tmp_path / "other")
    assert again.import_csv(out) == (2, 0) and again.rows() == lib.rows()


def test_the_values_of_inks_json_move_into_the_table_once(tmp_path, qapp):
    import json as _json
    from ajslice.gui import presets_page as PG
    root = tmp_path / "data"
    root.mkdir()
    legacy = {"schema": PG.INK_SCHEMA, "selected": "TEST-OLD-1",
              "inks": {"TEST-OLD-1": {"values": {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5},
                                      "history": [{"field": "x"}]},
                       "TEST-OLD-2": {"values": {"active_fraction": 0.9}}}}
    (root / "inks.json").write_text(_json.dumps(legacy), encoding="utf-8")
    raw = (root / "inks.json").read_bytes()
    lib = PG.InkLibrary(root)
    assert lib.migrated == "Moved the values of 2 inks from inks.json into this table (once; inks.json is left as it was)."
    assert lib.ink_ids() == ["TEST-OLD-1", "TEST-OLD-2"] and lib.selected == "TEST-OLD-1"
    assert lib.values("TEST-OLD-1") == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": None}
    assert lib.values("TEST-OLD-2") == {"dried_density_g_cm3": None, "solids_fraction": None, "active_fraction": 0.9}
    assert (root / "inks.json").read_bytes() == raw                             # left as it was
    lib.delete_row(1)
    again = PG.InkLibrary(root)                                                 # once: never moved again
    assert again.migrated is None and again.ink_ids() == ["TEST-OLD-1"]
    # 2026-12-11 (1.9): the user's inks are kept in the records file (ledger row A4), so that is the file removed
    # here (was: ink_table.csv, the store of 1.1 – 1.8)
    (root / PG.RECORDS_FILE).unlink()
    assert PG.InkLibrary(root).ink_ids() == []
    # the sheet says it in one line
    from PySide6.QtWidgets import QWidget
    root2 = tmp_path / "data2"
    root2.mkdir()
    (root2 / "inks.json").write_text(_json.dumps(legacy), encoding="utf-8")
    host = QWidget()
    host.resize(1400, 900)
    sh = PG.PresetsSheet(host, presets=PG.PresetLibrary(root2), inks=PG.InkLibrary(root2), inks_csv=lambda: None,
                         current=lambda: 300, open_path=lambda *a: None, save_path=lambda *a: None,
                         toast=lambda *a, **k: None)
    sh.refresh()
    assert "Moved the values of 2 inks from inks.json" in sh.ink_banner._text.text()
    assert sh.ink_table.rowCount() == 2


# --------------------------------------------------------------------------- #
# §7 — no update check for now
# --------------------------------------------------------------------------- #
def test_no_update_check_in_1_1(win):
    import threading
    from PySide6.QtWidgets import QLabel
    from ajslice.gui import about
    assert about.UPDATE_CHECK_ENABLED is False
    assert win.app_settings is None and "app" not in win.settings.groups()
    assert not any("update" in w.text().lower() for w in win.settings.findChildren(QLabel))
    win._v11_p_startup()
    pump(0.3)
    assert not any(t.name == "ajslice-update-check" for t in threading.enumerate())
    assert about.UpdateChecker().start("file:///nowhere/feed.json") is False   # never starts, even when asked
    assert any(a.text() == "What's new" for a in win.menu.actions())            # What's new stays
