"""1.7a A11 (decided 2026-11-24): the smallest hole
that takes a pin follows the drop model, and a pin is tested against the other parts where they print.  Every model
here is SYNTHETIC: built here from boxes and discs, or a fixture of `fixtures/synthetic_v170`.  Numbers in docstrings
are (ours)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import pytest
import shapely
import shapely.affinity

from ajslice.model import ProcessProfile

PRESETS = ("300", "300-LFP", "300-NMC")
#: the width one drop needs, µm (ours: 2 · (stroke / 2 + 15 µm fit); stroke 55 µm at 300, 56.3 µm at 300-LFP / -NMC)
NEED_UM = {"300": 85.0, "300-LFP": 86.3, "300-NMC": 86.3}


def _profile(preset: str):
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40,
                                          user_supplied=("critical_angle_deg", "layer_height_um", "arc_diameter_um"))
    return ProcessProfile.from_nozzle(preset)


def _fixture(name: str):
    from pathlib import Path
    return Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v170" / name


# --------------------------------------------------------------------------------------------------------------------- #
# row S — the pin size floor is 2 · (one drop's printed radius + fit), read from the profile [ASSUMED reading of]
# --------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_the_smallest_hole_that_takes_a_pin_follows_the_drop_model(preset):
    """85.0 µm at preset 300, 86.3 µm at 300-LFP / 300-NMC (was 90 µm at all three): the keyring models' 88 µm hole
    takes the pin of one drop, printed 29 µm in radius (88 / 2 − 15); 0.1 µm under the need does not."""
    from ajslice.optimize.pins import loop_pin_size, one_drop_printed_mm, pin_clearance_mm, pin_need_mm
    from ajslice.model import printed_arc_radius_for
    prof = _profile(preset)
    clear, _ = pin_clearance_mm(prof)
    assert clear * 1000 == pytest.approx(15.0)
    r1 = one_drop_printed_mm(prof)
    assert r1 == pytest.approx(printed_arc_radius_for(prof, 0.5 * prof.droplet_mm)) == pytest.approx(
        prof.arc_stroke_mm / 2)
    assert pin_need_mm(prof, clear) * 1000 == pytest.approx(NEED_UM[preset])
    pz = loop_pin_size(prof, 0.044, clear)                     # (the 88 µm hole)
    assert pz is not None and pz["column"] and not pz["traced"] and pz["r_print"] == pytest.approx(0.029)
    need = NEED_UM[preset] / 2000.0
    one = loop_pin_size(prof, need, clear)
    assert one is not None and one["column"] and one["r_print"] == pytest.approx(r1)
    assert one["r_sec"] == pytest.approx(0.5 * prof.droplet_mm)  # (the one-drop column: ArcR = droplet / 2)
    assert loop_pin_size(prof, need - 0.05e-3, clear) is None


def test_the_floor_is_read_from_the_profile_not_a_constant():
    """One rule: a preset whose Arc prints a 60 µm stroke needs 2 · (30 + 15) = 90 µm; a 22 µm fit adds 14 µm."""
    from ajslice.optimize.pins import loop_pin_size, pin_need_mm
    p = _profile("300")
    p.arc_stroke_um = 60.0
    assert pin_need_mm(p, 0.015) * 1000 == pytest.approx(90.0)
    assert loop_pin_size(p, 0.044, 0.015) is None              # (88 µm: under that preset's need)
    assert pin_need_mm(_profile("300"), 0.022) * 1000 == pytest.approx(99.0)


def test_the_floor_is_recorded_as_assumed_with_the_decision():
    from ajslice import assumptions as A
    a = A.find("PIN_ONE_DROP_ARC_D", "ajslice.optimize.pins")
    assert a is not None and a.value() == 0.5
    # 2026-12-13 (1.9): the source no longer cites a decision number; it names the maintainer and the date
    assert "[ASSUMED]" in a.source and "maintainer, 2026-11-24" in a.source
    assert "85.0 µm" in a.decides and "86.3 µm" in a.decides


def test_the_loose_reason_states_the_new_need():
    """The pin chain's reason and record for a hole too small: "a pin of one drop needs 85 µm" (was 90 µm)."""
    from ajslice.optimize.pins import _entry
    small = {"i": 0, "a": 0, "b": 1, "kind_": "loose", "orig": "locked",
             "why": "the loop's hole is 80 µm across at its narrowest; a pin of one drop needs 85 µm",
             "small": {"hole_mm": 0.080, "need_mm": 0.085}}
    from ajslice.optimize.pins import pin_need_mm
    room = pin_need_mm(_profile("300"), 0.015)
    e = _entry(small, {"room": room}, 0.0875, 0.002, {}, {}, {}, [], loop=True)
    assert e["need_um"] == 85.0 and "needs 85 µm" in e["text"] and "90 µm" not in e["text"]


# --------------------------------------------------------------------------------------------------------------------- #
# row J — a pin is tested against the other parts in the pose they print in; assembled, the fit alone applies
# --------------------------------------------------------------------------------------------------------------------- #
def test_a_pin_is_tested_where_the_other_part_prints():
    """A pin's strut, pad and pin 40 µm from another part as assembled: no clash where that part prints laid apart
    (0.5 mm away), a clash of 40 µm where both print in place (the 88 µm gap), and none where the pin's own part prints
    away from its place."""
    from ajslice.optimize.pins import _print_clash
    g = 0.0875
    F = shapely.Point(0.0, 0.0).buffer(0.03)
    wire = shapely.box(0.07, -0.2, 0.1, 0.2)                   # (40 µm from the pin's edge)
    e = {"i": 0, "P": 0, "C": 2, "F": F, "print_near": [1]}
    other = [[F], [wire], [shapely.box(5, 5, 6, 6)]]
    clash = _print_clash([e], other, {}, g)
    assert len(clash) == 1 and clash[0][1] == 1 and clash[0][2] == pytest.approx(0.040, abs=1e-4)
    apart = [[F], [shapely.affinity.translate(wire, 0.5, 0.0)], other[2]]
    assert _print_clash([e], apart, {1: (0.5, 0.0)}, g) == []
    own_away = [[shapely.affinity.translate(F, -0.5, 0.0)], [wire], other[2]]
    assert _print_clash([e], own_away, {0: (-0.5, 0.0)}, g) == []
    assert _print_clash([dict(e, print_near=[])], other, {}, g) == []


def test_a_clash_that_remains_keeps_its_message_with_the_distance():
    """Where even the fit as assembled leaves no pin (the pin's centre within the other part), the link keeps the
    measured message of 1.7a: "its pin would stand N µm from part k (closer than the 88 µm print gap)"."""
    import re
    from ajslice.optimize.pins import _strut_clash_why
    g = 0.0875
    c = (0.0, 0.0)
    pin = shapely.Point(c).buffer(0.029)
    strut = shapely.box(-0.3, -0.03, 0.0, 0.03)
    pad = shapely.Point(c).buffer(0.06)
    wire = [shapely.box(0.04, -0.2, 0.07, 0.2)]                 # (11 µm from the pin's edge)
    bodies_ = [[strut], [wire[0]], [pad]]
    F = shapely.union_all([strut, pad, pin]).difference(wire[0].buffer(g))
    why = _strut_clash_why(F, strut, c, {"r_print": 0.029}, strut, pad, [1], bodies_, g)
    m = re.search(r"its pin would stand (\d+) µm from part 2 \(closer than the 88 µm print gap\)", why)
    assert m and int(m.group(1)) == 11


@pytest.mark.parametrize("preset,size_mm", [("300-LFP", 0.3)])   # (× 0.75 at 300: test_v17a_w2_joints)
def test_two_wires_through_one_loop_take_the_rules_pin(preset, size_mm):
    """`two_wires_one_loop` (both wires pass through part 3's one hole): × 1 at 300-LFP was "its pin would stand 65 / 45
    µm from part k (closer than the 161 µm print gap)" for both links.  The
    other wire's link is loose (the hole holds the first pin), so that wire prints laid apart: the pin keeps the fit
    from it as assembled and the gap where they print — link 1 takes the rule's pin, link 2 says the hole is taken."""
    import trimesh
    from ajslice.optimize.pins import articulate_pins
    from ajslice.optimize.stack import stack_from_mesh
    prof = _profile(preset)
    st = stack_from_mesh(trimesh.load(str(_fixture("SYNTH_v170_two_wires_one_loop.stl"))), prof,
                         target_height_mm=size_mm, name="two_wires_one_loop")
    _out, rep = articulate_pins(st, prof, join_hooked=False)
    links = [x for x in rep.params["links"] if x.get("state") != "separate"]
    texts = [str(x.get("text") or "") for x in links]
    assert rep.params["links_pins"] == 1, texts
    assert not any("its pin would stand" in t or "where they print (closer" in t for t in texts), texts
    loose = [t for x, t in zip(links, texts) if x.get("state") == "loose"]
    assert len(loose) == 1 and "already holds the pin of link" in loose[0]
    assert "prints 0." in loose[0]                             # (the other wire prints away from its place)


@pytest.mark.parametrize("preset", ["300"])
def test_the_keyring_pairs_88_um_hole_takes_the_pin_of_one_drop(preset):
    """`kr_base` at 300 µm (× 1): its 88 µm hole was loose ("a pin of one drop needs 90 µm"); it now takes the pin of
    one drop, a 58 µm column (2 · (44 − 15)), 15 µm clear all round as designed, with its fit as printed stated (ours:
    19 µm at preset 300)."""
    import trimesh
    from ajslice.optimize.pins import articulate_pins
    from ajslice.optimize.stack import stack_from_mesh
    prof = _profile(preset)
    st = stack_from_mesh(trimesh.load(str(_fixture("SYNTH_v170_kr_base.stl"))), prof, target_height_mm=0.3,
                         name="kr_base")
    _out, rep = articulate_pins(st, prof, join_hooked=False)
    (e,) = rep.params["links"]
    assert e["state"] != "loose" and rep.params["links_pins"] == 1, e.get("text")
    assert "58 µm pin (one drop column" in e["text"] and "88 µm at its narrowest: 15 µm clear all round" in e["text"]
    fp = e.get("fit_printed") or {}
    assert fp.get("clear_um") is not None and "as printed" in e["text"]
