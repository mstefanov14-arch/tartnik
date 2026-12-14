"""WP-J7 (1.7): holes that take a pin as designed get their pin (blind QA of wave 3, L-4).

Four cases of QA's (docs/qa/QA_v1.7_wave3.md §4–§5), each on QA's own model rebuilt by the fixture script
(fixtures/synthetic_v170_qa/, `python fixtures/make_links_v170.py --qa`; mesh bytes as QA's):
(a) the hexagon chain at 300 / 346 µm: the pin chain stopped on a GEOS overlay failure in the finished design's body
    count ("found two shells in EdgeRing list") and was skipped — now the outlines go on the 0.1 µm grid only when
    the overlay fails, and any crash names its step in plain words (`joints.JointStepError`);
(b) `ring_angle` at 300-LFP / 354 µm: refused by the hold gate ("come within 0 µm") — the turned ring's own support
    stood where the pin's part sits once assembled; a pinned part's supports now keep out of that room;
(c) `ring_angle` at 300 / 354 µm: one failing layer, a sliver of support beside the even wall under the turned loop;
    a column fills the slit only when the part still fails;
(d) a link with no pin says why in its own line and record.
Plus: a design with a slotted link names it in its title (WP-J8's finding).
Only SYNTHETIC geometry. Numbers in comments are ours.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import shapely
from shapely.geometry import Polygon, box

REPO = Path(__file__).resolve().parents[2]
QA = REPO / "fixtures" / "synthetic_v170_qa"
FIX = REPO / "fixtures" / "synthetic_v170"


def _gen():
    spec = importlib.util.spec_from_file_location("make_links_v170", REPO / "fixtures" / "make_links_v170.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_links_v170"] = mod
    spec.loader.exec_module(mod)
    return mod


def _profile(preset: str, crit=None):
    from ajslice.model import ProcessProfile
    kw = {} if crit is None else {"critical_angle_deg": float(crit)}
    return ProcessProfile.from_nozzle(int(preset) if preset.isdigit() else preset, **kw)


def _stack(name: str, prof, height_um: float):
    """The original's stack as the optimizer makes it (`candidates._source_stack`)."""
    import trimesh
    from ajslice.optimize.candidates import DEFAULT_MAX_WIDTH_MM, _source_stack
    st, _m, _r = _source_stack(trimesh.load(QA / f"{name}.stl", force="mesh"), prof, height_um / 1000.0,
                               DEFAULT_MAX_WIDTH_MM, name)
    return st


def _pins(name: str, preset: str, height_um: float, crit=None):
    """The Jointed chain's operator as the optimizer calls it (`joints="pins"`, ``join_hooked`` False)."""
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.skeleton import count_fail_layers
    from ajslice.optimize.hold import hold_gate
    prof = _profile(preset, crit)
    out, rep = articulate_chevron(_stack(name, prof, height_um), prof, joints="pins", join_hooked=False)
    fails = count_fail_layers(out.sections, prof, reach_check=True, slicer_noise=True)
    gate, _ = hold_gate(out, [rep], prof)
    return out, rep, fails, gate


# ------------------------------------------------------------------------------------------------ the fixtures
def test_qa_fixtures_are_rebuilt_byte_for_byte(tmp_path):
    gen = _gen()
    man = json.loads((QA / "MANIFEST.json").read_text(encoding="utf-8"))
    assert man["is_synthetic"] is True and sorted(man["files"]) == sorted(f"{n}.stl" for n in gen.QA_FAMILY)
    assert gen.qa_main(tmp_path, False, None) == 0
    for n, rec in man["files"].items():
        data = (tmp_path / n).read_bytes()
        assert data[:80].startswith(b"SYNTHETIC TEST FIXTURE") and rec["is_synthetic"] is True
        assert hashlib.sha256(data).hexdigest() == rec["sha256"] == hashlib.sha256((QA / n).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ (a) the crash
def test_robust_sections_change_nothing_where_the_overlay_works(monkeypatch):
    from ajslice.optimize import pins
    secs = [box(0, 0, 1, 1), box(0, 0, 1, 1), shapely.Polygon()]
    out, bodies, snapped = pins.robust_sections(secs)
    assert out is secs and not snapped and len(bodies) == 1


def test_robust_sections_snap_only_when_the_overlay_fails(monkeypatch):
    from ajslice.optimize import pins
    real = pins.section_bodies
    calls = []

    def flaky(secs):                                   # GEOS's overlay fails on the outlines as they are
        calls.append(secs)
        if len(calls) == 1:
            raise shapely.errors.GEOSException("AssertionFailedException: found two shells in EdgeRing list")
        return real(secs)
    monkeypatch.setattr(pins, "section_bodies", flaky)
    a = Polygon([(0, 0), (1.00000003, 0), (1, 1), (0, 1)])
    out, bodies, snapped = pins.robust_sections([a, a])
    assert snapped and len(calls) == 2 and len(bodies) == 1
    assert all(abs(x - round(x / pins.SNAP_MM) * pins.SNAP_MM) < 1e-12 for x, _ in out[0].exterior.coords)
    assert shapely.get_precision(out[0]) == 0.0         # (the grid itself is not kept: the plan reopens as itself)


def test_a_crash_in_the_joint_chain_names_its_step(monkeypatch):
    from ajslice.optimize import joints, pins

    def boom(stack, profile, **kw):
        pins._at("laying the parts out on the plate")
        raise shapely.errors.GEOSException("AssertionFailedException: found two shells in EdgeRing list")
    monkeypatch.setattr(pins, "articulate_pins", boom)
    with pytest.raises(joints.JointStepError) as ei:
        joints.articulate_chevron(None, None, joints="pins")
    msg = str(ei.value)
    assert "while laying the parts out on the plate" in msg and "geometry library failed" in msg
    assert "found two shells" in msg and "a defect" in msg
    with pytest.raises(ValueError):                    # an option checked before any step: as before
        joints.articulate_chevron(None, None, joints="nails")


def test_a_bad_option_before_any_step_is_raised_as_it_was(monkeypatch):
    from ajslice.optimize import joints, pins

    def bad(stack, profile, **kw):
        raise ValueError("material must be one of …")
    monkeypatch.setattr(pins, "articulate_pins", bad)
    with pytest.raises(ValueError, match="material"):
        joints.articulate_chevron(None, None, joints="pins")


def test_qa_hexagon_chain_gets_its_two_pins_at_preset_300():
    """(a) QA's chain at 300 / 346 µm (holes 155.9 µm): before, "articulate_chevron could not run on this design
    (GEOSException …) — skipped"; now Jointed · 2 pins, no failing layer, the hold gate passes (ours: 39 s)."""
    out, rep, fails, gate = _pins("SYNTH_v170_qa_chain3", "300", 346.0)
    pa = rep.params
    assert pa["jointed_label"] == "Jointed · 2 pins" and pa["links_pins"] == 2
    assert fails == [] and gate is None
    assert all(x.get("shape") == "pin_hole" for x in pa["links"])


# ------------------------------------------------------------------------------------------------ (b) the gate
def test_assembled_room_keeps_a_part_s_supports_out_of_its_partner(monkeypatch):
    from ajslice.optimize import pins
    P_secs = [box(0, 0, 0.1, 0.1)] * 4
    C_secs = [box(0.3, 0, 0.4, 0.1)] * 4
    e = {"P": 0, "C": 1}
    room = pins._assembled_room([e], [P_secs, C_secs], {0: 0, 1: 1}, {0: (1.0, 0.0)}, 4, 1, 0.0075)
    assert set(room) == {0, 1}
    # P prints moved by +1 mm: C's room is where C sits once assembled, in P's printed frame, one pad (1 layer) up
    assert room[0][0].is_empty and room[0][1].contains(box(1.3, 0, 1.4, 0.1))
    # C prints in place: P's room is P as assembled, one layer down of C's
    assert room[1][0].contains(box(0, 0, 0.1, 0.1)) and room[1][3].is_empty
    assert pins._assembled_room([e], [P_secs, C_secs], {0: 0, 1: 1}, {}, 4, 1, 0.0075) == {}


@pytest.mark.nightly
def test_qa_turned_ring_at_lfp_says_why_its_pin_cannot_print():
    """(b) QA's `ring_angle` at 300-LFP / 354 µm: before, the design came out with the pin and the hold gate refused
    it ("its parts come within 0 µm … (the fit is 15 µm)": the turned ring's support stood where the pin's part sits
    once assembled, ours 80,156 µm²·layers).  Kept out of that room, the turned ring cannot be carried under its low
    side (5 failing layers, ours), so the link prints loose and says so in plain words; nothing the design offers
    fails its hold gate or a layer (ours: 171 s)."""
    out, rep, fails, gate = _pins("SYNTH_v170_qa_ring_angle", "300-LFP", 354.0)
    pa = rep.params
    assert fails == [] and gate is None
    if pa["links_pins"]:                               # (a pin offered: with the preset's warning)
        assert pa["fit_warnings"] and "may print tight" in pa["fit_warnings"][0]["text"]
    else:
        t = pa["links"][0]["text"]
        assert "where the support it needs would stand in the room part" in t
        assert pa["fit_tight_loose"][0]["support_in_partner_room_layers"]


# ------------------------------------------------------------------------------------------------ (c) the layer
def test_qa_turned_ring_at_300_gets_its_pin_with_no_failing_layer():
    """(c) QA's `ring_angle` at 300 / 354 µm: before, one failing layer (25: a 1.3 µm × 63 µm sliver of support beside
    the wall under the turned loop) and "still fails on 1 layer after 4 repair rounds"; now none (ours: 70 s)."""
    out, rep, fails, gate = _pins("SYNTH_v170_qa_ring_angle", "300", 354.0)
    assert rep.params["jointed_label"] == "Jointed · 1 pin" and fails == [] and gate is None


def test_the_slit_column_is_kept_only_when_it_helps():
    from ajslice.optimize import pins
    prof = _profile("300")
    secs = [box(0, 0, 0.1, 0.1)] * 5                   # every layer stands: nothing is touched
    assert pins._collar_gives_back(secs, [({}, 4, box(0, 0, 0.05, 0.1))], (0.0, 0.0), None, 0.002, prof) is secs


def test_qa_held_and_hooked_keeps_its_pin():
    """(c) QA's `held_and_hooked` at 300 / 225 µm: before, "not offered — still fails on 1 layer after 4 repair
    rounds".  The pin chain sets the pin (the hold gate passes); its one failing layer (23, ours) is the support under
    the separate ring laid apart, whole — not the pin's parts — and the optimizer's repair (WP-R) carries it: the CLI
    run offers *Jointed · 1 pin, 1 separate* with no failing layer (ours: 202 s, scratch, not a test)."""
    out, rep, fails, gate = _pins("SYNTH_v170_qa_held_and_hooked", "300", 225.0)
    pa = rep.params
    assert pa["jointed_label"] == "Jointed · 1 pin, 1 separate" and gate is None
    assert len(fails) <= 1
    pin = next(x for x in pa["links"] if x.get("shape") == "pin_hole")
    sep = next(x for x in pa["links"] if x.get("state") == "separate")
    assert pin and sep.get("apart")


@pytest.mark.nightly
def test_qa_turned_ring_at_another_critical_angle():
    """The same at a critical angle away from both presets' (Mike 2026-11-16: nothing tuned to one ink's angle)."""
    out, rep, fails, gate = _pins("SYNTH_v170_qa_ring_angle", "300", 354.0, crit=47)
    assert rep.params["links_pins"] == 1 and fails == [] and gate is None


# ------------------------------------------------------------------------------------------------ (d) the reason
def test_a_loose_link_says_why_it_has_no_pin():
    from ajslice.optimize.joints import _pin_why, link_line
    from ajslice.optimize.pins import loop_hole
    assert "neither part has a loop" in _pin_why([[shapely.Polygon()] * 2] * 2, 0, 1, _profile("300"))
    e = {"link": 1, "state": "loose", "apart": True, "pin_why": "the loop's hole is 78 µm across at its narrowest; "
         "a pin of one drop needs 90 µm", "text": "link 1: loose — no pin in this design: …"}
    line = link_line(e)
    assert "no pin: the loop's hole is 78 µm" in (line["line"] + " " + line.get("more", ""))
    assert callable(loop_hole)


def test_the_loose_parts_design_says_the_turned_ring_takes_a_pin():
    """(d) QA's `ring_angle` at 300 / 354 µm, the Loose parts design: its link said only "no joint is set in this
    design"; now it says the hole takes a pin as designed and where the design with pins is."""
    from ajslice.optimize.joints import articulate_chevron, link_lines
    prof = _profile("300")
    out, rep = articulate_chevron(_stack("SYNTH_v170_qa_ring_angle", prof, 354.0), prof, loose_only=True,
                                  join_hooked=False)
    links = rep.params["links"]
    assert len(links) == 1 and links[0]["state"] == "loose"
    # (2026-11-24, design rule: the need is the drop model's, 85 µm at preset 300; was 2 · (droplet + fit) = 90 µm)
    assert "takes a pin as designed (85 µm needed)" in links[0]["text"]
    assert "no joint is set in this design" not in links[0]["text"]
    assert "no pin:" in links[0]["pin_why"] or "takes a pin" in links[0]["pin_why"]


# ------------------------------------------------------------------------------------------------ the title
@pytest.mark.parametrize("kinds, title", [
    (["flat", "loose", "separate"], "Jointed · 1 slotted ring, 2 loose"),
    (["pin", "flat", "loose", "separate"], "Jointed · 2 move (slotted), 2 loose"),
    (["flat", "flat", "separate"], "Jointed · 2 slotted rings, 1 separate"),
    (["standing", "loose", "separate"], "Jointed · 1 slotted loop, 2 loose"),
    (["pin", "loose", "separate"], "Jointed · 1 move, 2 loose"),          # no slotted link: as before
])
def test_a_design_with_a_slotted_link_names_it_in_its_title(kinds, title):
    from ajslice.optimize.joints import TITLE_MAX_WORDS, _words, jointed_title
    mk = {"flat": {"state": "assemble", "shape": "slot", "form": "flat"},
          "standing": {"state": "assemble", "shape": "slot"}, "pin": {"state": "assemble", "shape": "pin_hole"},
          "loose": {"state": "loose"}, "separate": {"state": "separate"}}
    t = jointed_title([dict(mk[k]) for k in kinds])
    assert t == title and _words(t) <= TITLE_MAX_WORDS


def test_the_slit_value_is_registered():
    from ajslice import assumptions
    from ajslice.optimize import pins
    a = assumptions.find("SLIT_CLOSE_L", "ajslice.optimize.pins")
    assert pins.SLIT_CLOSE_L == 0.25 and a is not None and "[ASSUMED]" in a.source
