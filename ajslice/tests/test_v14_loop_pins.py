"""
v1.4 — the Jointed pin stands IN THE LOOP THE PART ALREADY HAS (`optimize.pins._loop_pins`).

Mike 2026-11-08 18:15 (on the pins placed beside the joint): "Wouldn't the correct approach be to take the hole that
already exists in the body on the x-y plane, Make a vertical pillar that fits in that pre-existing geometry, and making
a much smaller straight flat strut on the main body? … For a good fit, the pin and hole dimensions should also be
toleranced."  His answers: 15 µm clearance (half a droplet at preset 300), a round pin in the hole as it is, the part
with the knob gets the strut + pin (so a main body with the loop is set onto it); 18:30, of three mappings drawn: "3.
pad under the loop for a bit of extra material strength".

SYNTHETIC geometry only, built here: a knob part (a block, a bar on the substrate and a post) whose post stands in a
floating ring of a loop part; a chain of three; and a design with no loop (it keeps the 1.4 pin and new hole).
"""
from __future__ import annotations

import math

import pytest
import shapely

from ajslice.model import ProcessProfile

H = 0.002
N = 80
RING_C = (0.75, 0.0)
RING_IN, RING_OUT = 0.12, 0.25


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)                            # critical 40°


def _stack(bodies, name):
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import EMPTY, as_section
    secs = []
    for k in range(N):
        gs = [b[k] for b in bodies if b[k] is not None and not b[k].is_empty]
        secs.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
    xs = shapely.union_all([s for s in secs if not s.is_empty]).bounds
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * H for k in range(N)], layer_height_mm=H, name=name,
                        meta={"extents_mm": [xs[2] - xs[0], xs[3] - xs[1], N * H]})


def _knob(x0: float, c: tuple):
    """SYNTHETIC: the knob from a part's edge at x0: a bar on the substrate (layers 0–19) out to a post at `c` that
    stands up through a ring (layers 0–69)."""
    bar = shapely.box(x0 - 0.05, c[1] - 0.05, c[0], c[1] + 0.05)
    post = shapely.Point(c).buffer(0.06, quad_segs=16)
    return [shapely.union_all([bar, post]) if k < 20 else (post if k < 70 else None) for k in range(N)]


def _ring(c: tuple):
    """SYNTHETIC: a ring on layers 30–49 around `c` (a hole Ø 240 µm), reaching +x into its part, standing on two legs
    (its sides beyond |y| > the hole's radius, layers 0–29): the knob's bar passes between them, under the ring."""
    a = shapely.Point(c).buffer(RING_OUT, quad_segs=16).difference(shapely.Point(c).buffer(RING_IN, quad_segs=16))
    legs = a.difference(shapely.box(c[0] - 1, c[1] - RING_IN, c[0] + 1, c[1] + RING_IN))
    return [a if 30 <= k < 50 else (legs if k < 30 else None) for k in range(N)]


def _part(block, *extras):
    from ajslice.optimize.stack import as_section
    return [as_section(shapely.union_all([block] + [e[k] for e in extras if e[k] is not None])) for k in range(N)]


def _pair():
    """SYNTHETIC: part A (a block with a knob) and part B (a block with a ring around A's post)."""
    a = _part(shapely.box(-1.0, -0.4, 0.0, 0.4), _knob(0.0, RING_C))
    b = _part(shapely.box(0.95, -0.4, 1.95, 0.4), _ring(RING_C))
    return [a, b]


def _chain():
    """SYNTHETIC: A's knob in B's ring, B's knob in C's ring."""
    c2 = (RING_C[0] + 2.2, 0.0)
    a = _part(shapely.box(-1.0, -0.4, 0.0, 0.4), _knob(0.0, RING_C))
    b = _part(shapely.box(0.95, -0.4, 1.95, 0.4), _ring(RING_C), _knob(1.95, (c2[0], 0.0)))
    c = _part(shapely.box(c2[0] + 0.2, -0.4, c2[0] + 1.2, 0.4), _ring(c2))
    return [a, b, c]


def _run(prof, bodies, name):
    from ajslice.optimize.joints import articulate_chevron
    st = _stack(bodies, name)
    return st, *articulate_chevron(st, prof, joints="pins")


@pytest.fixture(scope="module")
def pair_run(p300):
    return _run(p300, _pair(), "SYNTH_loop_pair")


@pytest.fixture(scope="module")
def chain_run(p300):
    return _run(p300, _chain(), "SYNTH_loop_chain")


def _pins(rep):
    return [e for e in rep.params["links"] if e.get("state") == "assemble" and e.get("shape") == "pin_hole"]


def test_the_clearance_is_half_a_droplet_until_the_coupon_sets_it(p300):
    from ajslice.optimize.pins import pin_clearance_mm
    c, how = pin_clearance_mm(p300)
    assert c == pytest.approx(0.5 * p300.droplet_mm) and "[ASSUMED" in how
    assert c * 1000 == pytest.approx(15.0)                             # user/process answer at preset 300
    p2 = ProcessProfile.from_nozzle(300)
    p2.joint_fit_um = 22.0
    assert pin_clearance_mm(p2)[0] == pytest.approx(0.022)


def test_the_pin_fills_the_hole_less_the_clearance(p300):
    from ajslice.optimize.pins import loop_pin_size
    d = p300.droplet_mm
    # v1.5 (P3, 2026-11-09): maintainer 11:51 — the pin "should be solid once printed … a circular print, or a pillar like
    # we have on our test coupons, depending on the size": one Arc only while it leaves no core (≤ ¼ droplet across);
    # the manta's 77 µm wing pin (Arc 23.5 µm, a 17 µm core) is now a traced circular print, the 64 µm one a pillar
    small = loop_pin_size(p300, 0.0535, 0.015)                         # the manta's wing loop at 400 µm
    assert small["traced"] and not small["column"] and small["r_print"] == pytest.approx(0.0385) == small["r_sec"]
    # v1.6 (work-package, M1 — process rule, an R15 pillar prints 55 µm): a printed radius of r takes ArcR = r − line/2 +
    # d/2 (12.5 µm less, not 15), so a 47.5 µm hole's pin (Arc 20 µm, a 10 µm core) is now traced; a 45 µm hole's pin
    # (printed 30 µm, Arc 17.5 µm, a 5 µm core) is the pillar
    pillar = loop_pin_size(p300, 0.045, 0.015)
    assert pillar["column"] and not pillar["traced"] and \
        pillar["r_sec"] == pytest.approx(0.030 - p300.arc_stroke_mm / 2 + d / 2) == pytest.approx(0.0175)
    assert loop_pin_size(p300, 0.0475, 0.015)["traced"]
    wide = loop_pin_size(p300, RING_IN, 0.015)                         # wider than one drop column: a traced pillar
    assert not wide["column"] and wide["r_print"] == pytest.approx(RING_IN - 0.015) == wide["r_sec"]
    # 2026-11-24, design rule (maintainer 01:09, "sounds fine", read as yes to lowering [ASSUMED]): one drop is its printed radius by
    # the drop model, 27.5 µm at preset 300 (ours) — the 89.8 µm hole (was "not even one drop fits") now takes the pin
    # of one drop; 84.8 µm, 0.2 µm under the new need of 85 µm, does not
    from ajslice.optimize.pins import one_drop_printed_mm
    r1 = one_drop_printed_mm(p300)
    one = loop_pin_size(p300, d + 0.015 - 1e-4, 0.015)
    assert one["column"] and one["r_print"] == pytest.approx(d - 1e-4)
    assert loop_pin_size(p300, r1 + 0.015 - 1e-4, 0.015) is None       # not even one drop fits


def test_the_loop_is_found_in_the_part_that_has_it(p300):
    from ajslice.optimize.pins import loop_hole
    a, b = _pair()
    lp = loop_hole([a, b], 0, 1)
    assert lp is not None and lp["C"] == 1 and lp["P"] == 0
    assert lp["r_in"] == pytest.approx(RING_IN, rel=0.02)
    assert math.dist(lp["c"], RING_C) < 0.01


def test_the_pin_stands_in_the_ring_with_its_clearance(pair_run, p300):
    st, new, rep = pair_run
    pins = _pins(rep)
    assert len(pins) == 1 and rep.params["jointed_label"] == "Jointed · 1 pin"
    e = pins[0]
    assert e["moved_part"] == "2" and e["onto_part"] == "1"            # the ring part is set onto the knob part
    assert math.dist(e["xy_mm"], RING_C) < 0.01
    assert e["clearance_um"] == pytest.approx(15.0)
    assert e["pin_um"] == pytest.approx(e["hole_um"] - 30.0, abs=0.2)     # the hole's narrowest, less 15 µm a side
    assert 0.9 * 2 * RING_IN * 1000 <= e["hole_um"] <= 2 * RING_IN * 1000 + 1   # (as stood: the supports' slopes)
    assert "standing in the loops the parts already have" in rep.summary
    assert "the original joint's knob" in rep.summary                  # the knob went, and it says so


def test_the_loop_part_keeps_its_shape_and_rests_on_a_pad(pair_run, p300):
    """Mike: "pad under the loop" — the knob part's lowest layers (one line) carry a pad under the ring; the ring part,
    as assembled, sits one pad up and keeps every bit of its own material."""
    from ajslice.optimize.hold import _body_at
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    st, new, rep = pair_run
    asm = rep.params["assembly"]
    k_f = asm["lift_layers"]
    # v1.5 (P2, 2026-11-09): maintainer 11:51 "The pad in total to be up to 10 layers thick" (was one line, 28 layers)
    assert k_f == min(math.ceil(p300.line_width_mm / p300.layer_height_mm - 1e-9), 10)
    dz = {r["ids"][0]: r["dz_layers"] for r in asm["bodies"]}
    assert dz == {0: 0, 1: k_f}
    rec = next(r for r in asm["bodies"] if r["ids"][0] == 1)
    off = rec["offset_mm"]
    bodies = _body_sections(new, section_bodies(new.sections))
    bi = _body_at(bodies, [rec["point"][0] + off[0], rec["point"][1] + off[1], int(rec["point"][2])])
    ring_part = _pair()[1]
    import shapely.affinity as aff
    for k in (5, 35, 45, 60):                                          # its own material, where it prints
        orig = aff.translate(ring_part[k], off[0], off[1])
        assert bodies[bi][k].buffer(1e-6).covers(orig.buffer(-1e-4)), k
    pad = shapely.union_all([s for s in new.sections[:k_f] if s is not None and not s.is_empty])
    offa = next(r for r in asm["bodies"] if r["ids"][0] == 0)["offset_mm"]       # (the knob part may print apart)
    c = (RING_C[0] + offa[0], RING_C[1] + offa[1])
    under_loop = shapely.Point(c).buffer(RING_IN + 0.04).difference(shapely.Point(c).buffer(RING_IN))
    assert pad.covers(under_loop.buffer(-1e-3))


def test_the_loop_is_closed_down_to_its_base(pair_run, p300):
    """Mike 18:43: "on the layer 0 of the joints, why arent the holes completely closed off? There shouldnt be an open
    mouth" — below the ring (its legs leave it open at ±x) the loop part gets a ring round the hole down to layer 0;
    the hole itself stays clear for the pin."""
    import shapely.affinity as aff
    from ajslice.optimize.hold import _body_at
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    st, new, rep = pair_run
    rec = next(r for r in rep.params["assembly"]["bodies"] if r["ids"][0] == 1)
    off = rec["offset_mm"]
    bodies = _body_sections(new, section_bodies(new.sections))
    bi = _body_at(bodies, [rec["point"][0] + off[0], rec["point"][1] + off[1], int(rec["point"][2])])
    e = _pins(rep)[0]
    for k in (0, 10, 29):
        s = aff.translate(bodies[bi][k], -off[0], -off[1])
        rings = [q for q in shapely.get_parts(s) if q.geom_type == "Polygon"
                 and any(shapely.Polygon(r).contains(shapely.Point(RING_C)) for r in q.interiors)]
        assert rings, k                                                # a closed ring round the hole on this layer
        assert s.distance(shapely.Point(RING_C)) >= e["hole_um"] / 2000.0 - 1e-3, k   # the hole itself clear
    # v1.5 (P1, 2026-11-09): maintainer 11:51 — the wall under the loop is the loop's fullest slice extruded up from the base
    assert "one even wall from its base up to the loop's fullest slice" in e["text"]


def test_the_knob_part_lost_only_its_knob(pair_run, p300):
    import shapely.affinity as aff
    from ajslice.optimize.hold import _body_at
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    st, new, rep = pair_run
    rec = next(r for r in rep.params["assembly"]["bodies"] if r["ids"][0] == 0)
    off = rec["offset_mm"]
    bodies = _body_sections(new, section_bodies(new.sections))
    bi = _body_at(bodies, [rec["point"][0] + off[0], rec["point"][1] + off[1], int(rec["point"][2])])
    pin_r = _pins(rep)[0]["pin_um"] / 2000.0
    for k in (40, 60):                                                 # above the pad: the block, and the pin
        s = aff.translate(bodies[bi][k], -off[0], -off[1])
        near = s.intersection(shapely.box(0.0, -0.4, 1.2, 0.4))
        assert near.difference(shapely.Point(RING_C).buffer(pin_r + 1e-3)).area < 1e-4, k   # only the pin out there
        assert s.covers(shapely.box(-0.95, -0.35, -0.05, 0.35)), k     # the block itself kept


def test_a_chain_stacks_one_pad_per_link_and_slices_clean(chain_run, p300):
    from ajslice.optimize.repair import fail_layers
    from ajslice.optimize.skeleton import section_bodies
    from ajslice.pipeline import slice_sections
    st, new, rep = chain_run
    assert len(_pins(rep)) == 2
    assert rep.params["levels"] == {"1": 0, "2": 1, "3": 2}
    assert rep.params["roles"] == {"1": "pin", "2": "pin and loop", "3": "loop"}
    assert fail_layers(slice_sections(new, p300, name="t")) == [], rep.summary
    assert len(section_bodies(new.sections)) == 3 and rep.params["fused_links"] == 0
    assert not [w for w in rep.warnings if "within" in w or "one piece" in w], rep.warnings


def test_the_hold_gate_holds_the_parts_set_over_their_pins(pair_run, chain_run, p300):
    from ajslice.optimize.hold import hold_gate
    for st, new, rep in (pair_run, chain_run):
        why, info = hold_gate(new, [rep], p300)
        assert why is None, why
        assert info["pose"] == "assembled"


def test_scored_as_assembled_the_parts_stay_as_many_as_the_model_has(chain_run):
    """Mike 09:46: the parts made are the parts found — with pads on pads, each level keeps its own layer of air."""
    from ajslice.optimize.candidates import assembled_stack
    from ajslice.optimize.skeleton import section_bodies
    st, new, rep = chain_run
    a = assembled_stack(new, [rep])
    assert a is not None and len(section_bodies(a.sections)) == 3


def test_a_design_without_a_loop_keeps_the_pin_and_new_hole(p300):
    from ajslice.tests.test_v131_pins import _tab_and_tunnel
    from ajslice.optimize.stack import as_section
    A, B = _tab_and_tunnel(0.0)
    st, new, rep = _run(p300, [[as_section(x) for x in A], [as_section(x) for x in B]], "SYNTH_tab_tunnel")
    assert rep.params["joints"] == "pins" and "standing in the loops" not in rep.summary
