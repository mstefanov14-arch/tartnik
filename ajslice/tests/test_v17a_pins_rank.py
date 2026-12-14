"""1.7a package A3 (FOLLOWUPS_v1.7a rows B, C, H, L, P; Mike's go 2026-11-20 23:53): pin and slot decisions of
articulated models, and the name and rank of a design whose links are all loose.  Every model here is SYNTHETIC: built
here from boxes, rings and tori, or a fixture of `fixtures/synthetic_v170`.  Numbers in docstrings are (ours)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import shapely

from ajslice.model import ProcessProfile

PRESETS = ("300", "300-LFP", "300-NMC")


def _profile(preset: str, crit: float | None = None):
    if preset == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=crit or 40,
                                          user_supplied=("critical_angle_deg", "layer_height_um", "droplet_um"))
    return ProcessProfile.from_nozzle(preset)


# --------------------------------------------------------------------------------------------------------------------- #
# row L — a hole read as the width a pin of one drop needs takes that pin (the same rounding on both sides)
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_a_hole_as_wide_as_a_pin_of_one_drop_needs_takes_it(preset):
    """`kr_hole60` × 1.5 (a 90 µm hole, read 45.0 µm inscribed less float noise): "the loop's hole is 90 µm across …;
    a pin of one drop needs 90 µm" — loose.  Now the hole and the need are compared on the same rounding (the 0.1 µm
    grid): equal takes the pin of one drop; 0.1 µm under does not, and is shown under the need."""
    from ajslice.optimize.pins import hole_um_text, loop_pin_size, one_drop_printed_mm, pin_clearance_mm
    prof = _profile(preset)
    clear, _ = pin_clearance_mm(prof)
    # 2026-11-24, design rule (maintainer 01:09, "sounds fine", read as yes to lowering [ASSUMED]): one drop is its printed radius by
    # the drop model (27.5 µm at 300, 28.15 µm at 300-LFP / 300-NMC, ours), not one droplet (30 µm) — the need is
    # 85.0 / 86.3 µm (was d + clear, 90 µm); the same rounding on both sides as before
    r1 = one_drop_printed_mm(prof)
    need = r1 + clear                                  # (the inscribed radius a pin of one drop needs, mm)
    for r_in in (need, need - 1e-9, need + 1e-9):      # (exact; float noise either side)
        pz = loop_pin_size(prof, r_in, clear)
        assert pz is not None and pz["column"] and pz["r_print"] == pytest.approx(r1)
    assert loop_pin_size(prof, need - 0.05e-3, clear) is None    # (the hole 0.1 µm narrower)
    assert loop_pin_size(prof, need + 0.01, clear)["r_print"] == pytest.approx(need + 0.01 - clear)   # (as before)
    n_um = 2 * need * 1000
    assert hole_um_text(n_um - 0.1, n_um) == f"{n_um - 0.1:.1f}" and hole_um_text(n_um, n_um) == f"{n_um:.0f}"
    assert hole_um_text(n_um - 5.0, n_um) == f"{n_um - 5.0:.0f}"


def test_the_pin_size_line_and_the_loose_reason_agree_with_the_pin():
    """The Loose parts design's reason uses the same comparison: a 90 µm hole is said to take a pin as designed."""
    from ajslice.optimize.joints import _pin_why
    prof = _profile("300")
    ring = shapely.box(0, 0, 0.3, 0.3).difference(shapely.Point(0.15, 0.15).buffer(0.045 - 1e-10, quad_segs=256))
    knob = shapely.box(0.13, 0.13, 0.17, 0.17)
    raw = [[ring] * 4, [knob] * 4]
    rec: dict = {}
    why = _pin_why(raw, 0, 1, prof, rec=rec)
    # (2026-11-24, design rule: the reason states the need the decision uses, 85 µm at preset 300 by the drop model; it said
    # 90 µm while `loop_pin_size` already decided on 85 — A11's finding)
    assert "takes a pin as designed (85 µm needed)" in why and rec["pin_takes"]["need_um"] == 85.0


# --------------------------------------------------------------------------------------------------------------------- #
# row B — the flat slotted ring's gap: measured piece by piece of the cut, and never narrower than the wire + fit
# --------------------------------------------------------------------------------------------------------------------- #
def test_the_gap_is_measured_between_the_faces_of_one_cut():
    """A square ring (60 µm wire) with a 95 µm gap cut through its right wire and two notches 5 µm apart on its left
    wire: the notches' faces are never paired with the gap's (QA's rings_round at 300-LFP read 27 µm so)."""
    from ajslice.optimize.pins import _gap_width_mm
    ring = shapely.box(0, 0, 0.3, 0.3).difference(shapely.box(0.06, 0.06, 0.24, 0.24))
    gap = shapely.box(0.24, 0.1, 0.3, 0.195)
    notches = [shapely.box(0.0, 0.12, 0.03, 0.15), shapely.box(0.0, 0.155, 0.03, 0.185)]
    lost = shapely.union_all([gap] + notches)
    sec = ring.difference(lost)
    L = 0.055
    assert _gap_width_mm([sec] * 3, [lost] * 3, L) == pytest.approx(0.095, abs=1e-6)
    # notches alone leave no gap through the wire
    sec_n = ring.difference(shapely.union_all(notches))
    assert _gap_width_mm([sec_n], [shapely.union_all(notches)], L) is None


def test_the_floor_is_the_wire_as_it_prints_and_the_fit_each_side():
    from ajslice.optimize.pins import flat_gap_floor_mm
    assert flat_gap_floor_mm(0.052, 0.0021, 0.015) == pytest.approx(0.052 + 0.0042 + 0.030)
    assert flat_gap_floor_mm(0.060, 0.0, 0.015) == pytest.approx(0.090)


def _ring_pair_mesh(R_um: float = 65.0, r_um: float = 22.0):
    """QA's `rings_round` (SYNTHETIC, rebuilt here): two round rings through each other, A flat, B standing."""
    import manifold3d as M
    import numpy as np
    import trimesh
    U = 1e-3

    def torus():
        return M.CrossSection.circle(r_um * U, 32).translate([R_um * U, 0]).revolve(64)
    zc = R_um + r_um
    B = torus().rotate([90.0, 0.0, 0.0]).translate([0, 0, zc * U])
    A = torus().translate([R_um * U, 0, zc * U])
    mm = M.Manifold.compose([A, B]).to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts),
                           process=True)


def _pins_run(mesh, prof, height_um: float):
    from ajslice.optimize.pins import articulate_pins
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(mesh, prof, target_height_mm=height_um / 1000.0, name="SYNTH_v17a_rings_round")
    return articulate_pins(st, prof, join_hooked=False)


def _check_flat_gap(rep, prof):
    from ajslice.optimize.pins import FIT_TOL_UM, flat_gap_floor_mm, pin_clearance_mm
    clear, _ = pin_clearance_mm(prof)
    for s in rep.params.get("slotted") or []:
        if s.get("form") != "flat":
            continue
        floor = flat_gap_floor_mm(s["contour_um"] / 1000.0, s["grown_um"] / 1000.0, clear) * 1000.0
        assert s["gap_um"] is not None and s["gap_um"] >= floor - FIT_TOL_UM, (s["gap_um"], floor)
    for e in rep.params["links"]:
        if e.get("state") == "loose" and "narrower than part" in (e.get("text") or ""):
            assert "fit on each side" in e["text"]          # (no slotted form: the link says why)


@pytest.mark.parametrize("preset, crit", [("300-LFP", None),
                                          pytest.param("300", None, marks=pytest.mark.nightly),
                                          pytest.param("300", 65.0, marks=pytest.mark.nightly)])
def test_qa_rings_round_flat_ring_gap_passes_the_wire(preset, crit):
    """QA's rings_round × 1.15 (200.1 µm): at 300-LFP 1.7.0 offered a 27 µm gap for a 52 µm wire (ours, 48 s); now
    94.8 µm (and 93.8 µm at preset 300, 40°) — at three critical angles the gap passes the wire as it prints with the
    fit on each side, or no flat ring is offered and the link says why."""
    prof = _profile(preset, crit)
    out, rep = _pins_run(_ring_pair_mesh(), prof, 200.1)
    _check_flat_gap(rep, prof)
    if preset == "300-LFP":
        assert rep.params["links_slotted_flat"] == 1 and rep.params["slotted"][0]["gap_um"] > 80.0


def test_a_flat_ring_under_the_floor_is_not_made_and_the_link_says_why(monkeypatch):
    """The floor's own path: with the gap read narrower than the wire as it prints + the fit, the flat form is refused
    for that way, and a link with no slotted form left says why in plain words."""
    from pathlib import Path
    import trimesh
    import ajslice.optimize.pins as P
    from ajslice.optimize.stack import stack_from_mesh
    prof = _profile("300")
    fix = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v170" / "SYNTH_v170_no_bodies.stl"
    st = stack_from_mesh(trimesh.load(str(fix)), prof, target_height_mm=0.3, name="SYNTH_v170_no_bodies")
    monkeypatch.setattr(P, "_gap_width_mm", lambda secs, lost, L: 0.010)
    out, rep = P.articulate_pins(st, prof, join_hooked=False, slot_forms=("flat",))
    assert not rep.params.get("links_slotted_flat")
    (e,) = [x for x in rep.params["links"] if x.get("state") == "loose"]
    assert "the gap in part" in e["text"] and "10 µm wide, narrower than part" in e["text"]


# --------------------------------------------------------------------------------------------------------------------- #
# row H — the as-printed estimate never makes a link loose
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_tight_pin_whose_design_fails_layers_keeps_its_pin_and_warns(monkeypatch):
    """`tilt90` × 1.5 at 300-LFP / 300-NMC: "as printed its pin would sit 9 µm clear of the hole, under the 15 µm it
    needs" was the only reason the link printed loose.  Now the pin stays with the warning and its design goes on to
    the repair like any other (the optimizer then offers it: 0 FAIL, ours)."""
    import ajslice.optimize.pins as P
    from ajslice.tests.test_v14_loop_pins import _pair, _run
    from ajslice.tests.test_v17_j1b import _short_measure
    prof = ProcessProfile.from_nozzle(300)
    monkeypatch.setattr(P, "fit_as_printed", _short_measure(P, [], 0.0))
    monkeypatch.setattr(P, "_tight_design_fails", lambda secs, prof_: [12])
    st, new, rep = _run(prof, _pair(), "SYNTH_v17a_tight_fails")
    pins = [x for x in rep.params["links"] if x.get("state") == "assemble"]
    assert len(pins) == 1 and pins[0]["fit_tight"] and pins[0]["fit_warning"]
    assert not any("as printed its pin would sit" in (x.get("text") or "") for x in rep.params["links"])
    assert rep.params["fit_tight_loose"] == []


# --------------------------------------------------------------------------------------------------------------------- #
# row C — a loose link says what the design with pins did with it
# --------------------------------------------------------------------------------------------------------------------- #
def _cand(name, links, op="articulate_chevron", **params):
    from ajslice.optimize.candidates import Candidate
    from ajslice.optimize.contracts import OpReport
    return Candidate(name=name, intent="preserve", ops=[OpReport(op=op, params={"links": links, **params})], stack=None)


def _loose(link=1, parts=(0, 1), hold="locked"):
    base = "the loop's hole (99 µm across at its narrowest) takes a pin as designed (90 µm needed)"
    return {"link": link, "state": "loose", "apart": True, "body_index": list(parts), "original_hold": hold,
            "pin_why": base, "pin_takes": {"hole_um": 99.0, "need_um": 90.0},
            "text": f"link {link}: loose — no pin in this design: {base}; part 2 prints 0.4 mm toward +y"}


def test_the_loose_link_names_the_slotted_form_the_pin_design_gave_and_why():
    """QA's rings_round at 300-LFP: the pin chain gave the link a flat slotted ring because "part 1 would lose 74 % of
    itself inside part 2's outline"; the loose design pointed to a pin design that did not exist."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize.joints import link_line
    slot = {"link": 1, "state": "assemble", "shape": "slot", "form": "flat", "body_index": [1, 0],
            "pin_why": "part 1 would lose 74 % of itself inside part 2's outline"}
    pin_c = _cand("Jointed · 1 slotted ring", [slot])
    loose_c = _cand("Jointed · 2 loose parts", [_loose()], loose_only=True)
    out = [pin_c, loose_c]
    chain_of = {id(pin_c): C.JOINTED_PINS_CHAIN, id(loose_c): C.JOINTED_FALLBACK_CHAIN}
    assert C.quote_pin_design(out, {C.JOINTED_PINS_CHAIN: {"links": [slot]}}, chain_of, []) == 1
    e = C._g5(loose_c).params["links"][0]
    assert "see the design with pins" not in e["text"] and "or its note says why not" not in e["text"]
    assert ("the design with pins (Jointed · 1 slotted ring, offered beside this one) gives it a flat slotted ring "
            "instead (no pin there: part 1 would lose 74 % of itself inside part 2's outline)") in e["pin_why"]
    assert e["pin_why"] in e["text"] and e["pin_design"]["kind"] == "flat slotted ring"
    ln = link_line(e)
    assert "no pin:" in ln["line"] + " " + ln.get("more", "")


def test_the_loose_link_quotes_why_the_pin_design_is_not_offered():
    """Scorecard `tilt45` × 1.5 at 300-LFP: "Pin joints: not offered — its links do not hold as it says: …" is the
    reason, and the loose link says it."""
    from ajslice.optimize import candidates as C
    loose_c = _cand("Jointed · 2 loose parts", [_loose()], loose_only=True)
    why = "its links do not hold as it says: link 1: assembled, its parts come within 0 µm of each other"
    pin_link = {"link": 1, "state": "assemble", "shape": "pin_hole", "body_index": [0, 1]}
    runs = {C.JOINTED_PINS_CHAIN: {"links": [pin_link], "why": why}}
    C.quote_pin_design([loose_c], runs, {id(loose_c): C.JOINTED_FALLBACK_CHAIN}, [])
    e = C._g5(loose_c).params["links"][0]
    assert e["pin_why"].endswith("; the design with pins is not offered: " + why)
    # … and from the skipped records when the pin design was dropped after the chain (a FAIL, a fused link)
    loose2 = _cand("Jointed · 2 loose parts", [_loose()], loose_only=True)
    sk = [{"output": "jointed", "chain": "Jointed · 1 pin", "text": "Jointed · 1 pin: not offered — 2 layer(s) FAIL"}]
    C.quote_pin_design([loose2], {C.JOINTED_PINS_CHAIN: {"links": [pin_link], "name": "Jointed · 1 pin"}},
                       {id(loose2): C.JOINTED_FALLBACK_CHAIN}, sk)
    assert C._g5(loose2).params["links"][0]["pin_why"].endswith("is not offered: 2 layer(s) FAIL")


def test_the_loose_link_names_the_pin_design_that_is_offered_and_its_own_reason():
    """Mike's manta at 390 µm, 300-LFP (1.7.0): the pin design was offered ("1 slotted loop, 4 loose") and its loose
    links had their reasons ("set over its pin, part 4 slides out sideways"); the loose design now says them."""
    from ajslice.optimize import candidates as C
    pl = {"link": 1, "state": "loose", "body_index": [0, 1],
          "pin_why": "set over its pin, part 4 slides out sideways (toward +x)"}
    pin_c = _cand("Jointed · 1 slotted loop, 4 loose", [pl])
    loose_c = _cand("Jointed · 6 loose parts", [_loose()], loose_only=True)
    C.quote_pin_design([pin_c, loose_c], {C.JOINTED_PINS_CHAIN: {"links": [pl]}},
                       {id(pin_c): C.JOINTED_PINS_CHAIN, id(loose_c): C.JOINTED_FALLBACK_CHAIN}, [])
    e = C._g5(loose_c).params["links"][0]
    assert "(Jointed · 1 slotted loop, 4 loose, offered beside this one) leaves it loose too (set over its pin" \
        in e["pin_why"]
    assert C._g5(pin_c).params["links"][0] is pl            # (the pin design itself is left as it is)


# --------------------------------------------------------------------------------------------------------------------- #
# row P — a design with no joint: its name, its line, its rank
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_design_with_no_joint_is_named_for_it():
    from ajslice.optimize import candidates as C
    from ajslice.optimize.contracts import OpReport
    rep = OpReport(op="articulate_chevron", params={"jointed_label": "Jointed · 6 loose parts", "links": []})
    assert C.articulated_name([rep], "x") == "Loose parts · 6, no joint"
    rep2 = OpReport(op="articulate_chevron", params={"jointed_label": "Jointed · 1 slotted loop, 4 loose"})
    assert C.articulated_name([rep2], "x") == "Jointed · 1 slotted loop, 4 loose"
    assert C.NO_JOINT_NAME.format(n=6) == "Loose parts · 6, no joint"


def test_a_captive_design_with_no_joint_says_the_parts_cannot_be_put_together():
    from ajslice.optimize import candidates as C
    from ajslice.optimize.joints import LINE_MAX, link_lines
    c = _cand("Loose parts · 2, no joint", [_loose()], loose_only=True, jointed_label="Jointed · 2 loose parts")
    sep = _cand("Separate parts", [{"link": 1, "state": "separate", "body_index": [0, 1]}])
    unheld = _cand("Loose parts · 2, no joint", [_loose(hold="loose")], loose_only=True,
                   jointed_label="Jointed · 2 loose parts")
    assert C.no_joint(c) and C.no_joint(unheld) and not C.no_joint(sep)
    assert C.say_no_joint([c, sep, unheld]) == 1
    p = C._g5(c).params
    assert p["links"][0]["no_assembly"] and "cannot be put together after printing" in p["links"][0]["text"]
    assert p["jointed_label"] == "Loose parts · 2, no joint" and "cannot be put together" in p["no_joint"]
    (ln,) = link_lines(c)
    assert ln["line"].startswith("Link 1: no joint — printed apart, the parts cannot be put together after printing")
    assert p["links"][0]["text"].startswith("link 1: loose, no joint — ")
    assert len(ln["line"]) <= LINE_MAX
    assert not C._g5(unheld).params["links"][0].get("no_assembly")     # (a link with a way out can be put back)
    assert C._g5(unheld).params["jointed_label"] == "Loose parts · 2, no joint"


def test_a_design_with_no_joint_ranks_below_one_that_keeps_a_joint():
    """Mike 2026-11-20 23:53 ("yes"): the manta at 390 µm, 300-LFP ranked "6 loose parts" (55 % volume match, as it
    prints) above "1 slotted loop, 4 loose" (99 %) — the deviation ranked first.  Now no joint ranks below a joint
    whatever the scores; a design that joins bodies still ranks below both (both intents)."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize.contracts import Metrics, OpReport

    def met(iou, bodies=(6, 6)):
        return Metrics(volume_iou=iou, silhouette_iou={"top": iou, "front": iou, "side": iou}, mean_dist_um=1.0,
                       max_dist_um=1.0, volume_ratio=1.0, added_mm3=0.0, removed_mm3=0.0, fail_layers=0,
                       warn_layers=0, print_time_s=60.0, elements={"bodies": list(bodies)})
    for intent in ("preserve", "solid"):
        loose = _cand("Loose parts · 6, no joint", [_loose(i, (i - 1, i)) for i in range(1, 6)], loose_only=True)
        joint = _cand("Jointed · 1 slotted loop, 4 loose",
                      [dict(_loose(1), state="assemble", shape="slot")] + [_loose(i, (i - 1, i)) for i in range(2, 6)])
        solid = C.Candidate(name="Solid body", intent=intent, ops=[OpReport(op="lowpoly_rigid")], stack=None)
        loose.metrics, joint.metrics, solid.metrics = met(0.99), met(0.55), met(0.9, (6, 1))
        loose.intent = joint.intent = intent
        for c in (loose, joint, solid):
            c.stack = SimpleNamespace(meta={})
        order = [c.name for c in sorted([loose, solid, joint], key=C._rank_key)]
        if intent == "preserve":
            assert order == ["Jointed · 1 slotted loop, 4 loose", "Loose parts · 6, no joint", "Solid body"]
        else:
            assert order.index("Jointed · 1 slotted loop, 4 loose") < order.index("Loose parts · 6, no joint")
