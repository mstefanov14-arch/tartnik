"""
v1.1.1 FIX11 — jointed links must hold together (Mike 2026-11-04 16:18: "the mantas articulation is not attached";
16:44: "could we theoretically make a solid hook from below? like hooking up into a gap?").

* the hold check (`optimize.hold`): every straight way out of each part against the others;
* the rule: a link the original holds still holds in the jointed design (locked; a hook from below is a partial hold,
  said so), else it is fused with the reason and a size; a link the original leaves loose stays apart, never "moves";
* the labels, and the gate that never offers a Jointed design whose links do not hold as it says.

Only SYNTHETIC geometry (fixtures/optimizer/synthetic, made by fixtures/make_synthetic_v111_fix11.py, or built here).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import shapely
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import SectionStack

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def p40():
    # user/process app values: preset 300, droplet 30 µm, layer 2 µm, critical 40°
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


def _stack(name: str, prof):
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(SYN / f"{name}.stl")), prof, name=name)


def _fails(result) -> int:
    return int(result.layer_status_counts().get("fail", 0))


def _gap_ok(new, g: float) -> None:
    from ajslice.optimize.hold import stack_bodies
    bodies = stack_bodies(new)
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            for a, b in zip(bodies[i], bodies[j]):
                if not a.is_empty and not b.is_empty:
                    assert a.distance(b) >= g * (1 - 1e-6)


@pytest.fixture(scope="module")
def hinge_p40(p40):
    from ajslice.optimize.joints import articulate_chevron
    st = _stack("SYNTH_pin_hinge", p40)
    new, rep = articulate_chevron(st, p40)
    return st, new, rep


# --------------------------------------------------------------------------- #
# the hold check
# --------------------------------------------------------------------------- #
def test_the_hold_check_finds_the_pin_hinge_locked(p40):
    """(a) two parts that hold as designed — a pin through a loop between two knuckles, like the manta's links."""
    from ajslice.optimize.hold import DIRECTIONS, stack_hold
    assert len(DIRECTIONS) == 66 and {"up", "down"} <= {n for n, _ in DIRECTIONS}
    bodies, r = stack_hold(_stack("SYNTH_pin_hinge", p40))
    assert len(bodies) == 2 and r.n_held == 2
    assert r.pairs[(0, 1)]["level"] == "locked" and r.pairs[(0, 1)]["free"] == []
    assert r.seconds < 30.0                                                  # seconds, not minutes


def test_an_arch_over_a_tongue_on_the_substrate_is_loose(p40):
    """(b) today's joint: an arch roofed over a tongue on the substrate — the tongue's part drops out downward."""
    from ajslice.optimize.hold import free_words, stack_hold
    bodies, r = stack_hold(_stack("SYNTH_arch_tongue", p40))
    assert len(bodies) == 2 and r.n_held == 0
    rec = r.pair(1, 0)                                                       # the tongue's ways off the arch
    assert rec["level"] == "loose" and "down" in rec["free"] and "up" not in rec["free"]
    assert "drops out downward" in free_words(rec["free"])


def test_a_tongue_with_stops_under_an_arch_is_only_hooked():
    """Built here: the same arch, the tongue's ends widened past the legs — it cannot slide out, only drop: a hook
    (one vertical way off), never called locked."""
    from ajslice.optimize.hold import hold_check, hooked_words
    n, h = 150, 0.002
    legs = shapely.union_all([shapely.box(-0.30, -0.2, -0.20, 0.2), shapely.box(0.20, -0.2, 0.30, 0.2)])
    roof = shapely.box(-0.30, -0.2, 0.30, 0.2)
    bar = shapely.box(-0.08, -0.6, 0.08, 0.6)
    stops = shapely.union_all([shapely.box(-0.4, 0.3, 0.4, 0.6), shapely.box(-0.4, -0.6, 0.4, -0.3)])
    arch = [legs if k < 125 else roof for k in range(n)]
    tongue = [shapely.union(bar, stops) if k < 75 else shapely.Polygon() for k in range(n)]
    r = hold_check([arch, tongue], h, pairs=[(0, 1)])
    rec = r.pair(1, 0)
    assert rec["level"] == "hooked" and rec["lifts"] == "down" and set(rec["free"]) >= {"down"}
    assert r.pair(0, 1)["lifts"] == "up" and hooked_words(r.pair(0, 1)) == "lifts straight off upward"


# --------------------------------------------------------------------------- #
# (a) the jointed version still holds — a hook from below turned over a lip
# --------------------------------------------------------------------------- #
def test_a_the_jointed_hinge_still_holds_and_prints(hinge_p40, p40):
    from ajslice.optimize.hold import hold_gate, stack_hold
    from ajslice.optimize.skeleton import count_fail_layers
    from ajslice.pipeline import slice_sections
    st, new, rep = hinge_p40
    e = rep.params["links"][0]
    # v1.3 (item 3, 2026-11-06): the title is ≤ 6 words; 1.2's long name stays in params["jointed_long"]
    assert rep.params["jointed_long"] == "Jointed (1 of 1 link locked)", rep.params["jointed_long"]
    assert rep.params["jointed_label"] == "Jointed · 1 locked", rep.params["jointed_label"]
    assert e["state"] == "locked" and e["moves"] and e["original_hold"] == "locked" and e["tier"] in (1, 2)
    assert rep.elements_after["locked_links"] == 1 and rep.elements_after["fused_links"] == 0
    bodies, r = stack_hold(new)                                              # the design as one stack, again
    assert len(bodies) == 2 and r.n_held == 2 and r.pairs[(0, 1)]["level"] == "locked"
    assert rep.params["hold"]["design"]["held"] == 2 and rep.params["hold"]["original"]["held"] == 2
    _gap_ok(new, rep.params["gap_um"] / 1000.0)
    assert count_fail_layers(new.sections, p40, reach_check=True, slicer_noise=True) == []
    assert _fails(slice_sections(new, p40)) == 0
    assert hold_gate(new, [rep], p40)[0] is None and hold_gate(new, [rep], p40, plain=True)[0] is None


def test_a_every_new_underside_grows_out_of_its_own_body_at_the_active_angle(hinge_p40, p40):
    """Mike: struts "40 degrees or MORE"; FIX11: every new underside a corbel at θa ≥ θc, never bridging the gap —
    what the joint added on each layer stands within the critical step of the same body's layer below."""
    from ajslice.optimize.hold import stack_bodies
    st, new, rep = hinge_p40
    assert rep.params["arch_angle_deg"] >= p40.critical_angle_deg
    lim = p40.layer_height_mm / math.tan(math.radians(p40.critical_angle_deg)) * 1.02
    noise = (0.5 * p40.droplet_mm) ** 2 * 0.25
    n_added = 0
    for body in stack_bodies(new):
        for k in range(1, new.n_layers):
            add = body[k].difference(st.sections[k])
            if add.area < 1e-9:
                continue
            n_added += 1
            out = add.difference(body[k - 1].buffer(lim))
            assert out.area < noise, (k, out.area)
    assert n_added > 100                                                     # the post, the ring, the head


def test_a_shorter_hinge_gets_a_plain_hook_said_as_hooked(p40):
    """Mike 2026-11-04 16:44, tier 3: at 440 µm tall a hook over a lip does not fit (it needs ≈ 484 µm), a plain hook
    from below does — a partial hold, named as hooked with the way it comes off, never "locked"; 0 FAIL (its ceiling
    keeps a vent of one droplet at the apex, so the slicer never reads a flat closing span)."""
    from ajslice.optimize.hold import hold_gate, stack_hold
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import stack_from_mesh
    from ajslice.pipeline import slice_sections
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), p40, target_height_mm=0.44, name="hinge")
    new, rep = articulate_chevron(st, p40)
    # v1.3 (item 3, 2026-11-06): the title is ≤ 6 words; 1.2's long name stays in params["jointed_long"]
    assert rep.params["jointed_long"] == "Jointed (1 of 1 link hooked, none locked)", rep.params["jointed_long"]
    assert rep.params["jointed_label"] == "Jointed · 1 hooked", rep.params["jointed_label"]
    e = rep.params["links"][0]
    assert e["state"] == "hooked" and e["tier"] == 3 and e["moves"] and e["original_hold"] == "locked"
    assert "lifts straight off upward" in e["hold_text"] and "hooked" in e["style"] and "locked" not in e["text"]
    assert any("only hooked" in w for w in rep.warnings)
    bodies, r = stack_hold(new)
    assert len(bodies) == 2 and r.pairs[(0, 1)]["level"] == "hooked"
    assert _fails(slice_sections(new, p40)) == 0
    assert hold_gate(new, [rep], p40)[0] is None and hold_gate(new, [rep], p40, plain=True)[0] is None


def test_a_too_small_at_lfp_is_fused_with_the_reason_and_a_size(lfp):
    """300-LFP's gap (161 µm): no printed joint holds — fused, with why and the size at which a hook would; never
    called moving.  v1.2 (B1, 2026-11-05): at 500 µm the hinge now gets a joint printed apart and assembled after
    (tier 4, tests/test_v12_joints.py), so the too-small case is checked at 200 µm tall, where neither a print-in-place
    hook nor an assembled joint fits (was: 500 µm tall, "the part is 500 µm tall")."""
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), lfp, target_height_mm=0.2, name="hinge")
    new, rep = articulate_chevron(st, lfp)
    # v1.3 (item 1, 2026-11-06): the Jointed design never fuses a link — where no hook and no assembled joint fits,
    # a pin is printed apart (tier 6; tests/test_v13_joints.py); the hooks' reasons (the height they need) stay in its
    # Why.  Was: "Jointed (0 of 1 link move: 1 fused)", fused with the size at which a hook would hold, 1 body
    assert rep.params["jointed_label"] == "Jointed · 1 pin hinge"
    e = rep.params["links"][0]
    assert e["state"] == "assemble" and e["shape"] == "pin" and e["moves"] and e["original_hold"] == "locked"
    assert "µm of height" in e["text"] and "the part is 200 µm tall" in e["text"]
    assert rep.elements_after["bodies"] == 2 and rep.elements_after["moving_links"] == 1
    assert rep.elements_after["fused_links"] == 0


# --------------------------------------------------------------------------- #
# (b) / (c) loose in the original: left as designed, never "moves"
# --------------------------------------------------------------------------- #
def test_b_todays_joint_on_the_loose_arch_is_never_called_moving(p40):
    """(b) G5 on the arch over a tongue: the original leaves it loose, so the jointed design says so — never "moves"."""
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.pipeline import slice_sections
    new, rep = articulate_chevron(_stack("SYNTH_arch_tongue", p40), p40)
    # v1.3 (item 3, 2026-11-06): the title is ≤ 6 words; 1.2's long name stays in params["jointed_long"]
    assert rep.params["jointed_long"] == "Jointed (0 of 1 link move: separate parts, as in the original)"
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts (2 parts, 1 link); was "Jointed · 1 separate part"
    assert rep.params["jointed_label"] == "Jointed · 2 separate parts"
    e = rep.params["links"][0]
    assert e["state"] == "separate" and not e["moves"] and e["original_hold"] == "loose"
    assert "drops out downward" in e["text"] and rep.elements_after["moving_links"] == 0
    assert _fails(slice_sections(new, p40)) == 0


def test_c_parts_the_original_leaves_loose_stay_apart_and_never_move(p40):
    from ajslice.optimize.candidates import articulated_name
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.pipeline import slice_sections
    st = _stack("SYNTH_parts_apart", p40)
    new, rep = articulate_chevron(st, p40)
    label = rep.params["jointed_label"]
    # v1.3 (item 3, 2026-11-06): the title is ≤ 6 words; 1.2's long name stays in params["jointed_long"]
    assert rep.params["jointed_long"] == "Jointed (0 of 1 link move: separate parts, as in the original)"
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts (2 parts, 1 link); was "Jointed · 1 separate part"
    assert label == "Jointed · 2 separate parts", label
    assert articulated_name([rep], "x") == label
    e = rep.params["links"][0]
    assert e["state"] == "separate" and not e["moves"] and not e["captured"] and e["original_hold"] == "loose"
    assert "separate parts, as in the original" in e["text"] and "nothing added to hold them" in e["text"]
    ea = rep.elements_after
    assert (ea["bodies"], ea["moving_links"], ea["fused_links"], ea["separate_links"]) == (2, 0, 0, 1)
    assert rep.params["styles"]["bracket"] == 0 and rep.params["styles"]["hook"] == 0     # only the gap
    _gap_ok(new, rep.params["gap_um"] / 1000.0)
    assert _fails(slice_sections(new, p40)) == 0


# --------------------------------------------------------------------------- #
# the gate and the words
# --------------------------------------------------------------------------- #
def test_the_hold_gate_refuses_a_link_said_to_hold_that_does_not(p40):
    import copy
    from ajslice.optimize.hold import hold_gate
    from ajslice.optimize.joints import articulate_chevron
    new, rep = articulate_chevron(_stack("SYNTH_arch_tongue", p40), p40)
    assert hold_gate(new, [rep], p40)[0] is None                             # it claims nothing
    bad = copy.deepcopy(rep)
    bad.params["links"][0].update(state="locked", original_hold="locked", moves=True)
    why, info = hold_gate(new, [bad], p40)
    assert why is not None and "said to be locked" in why and "drops out downward" in why, why
    assert info["links"] == {"1": "loose"}


def test_the_label_counts_only_links_that_hold_and_says_hooked():
    from ajslice.optimize.joints import jointed_label
    assert jointed_label(5, 0, 0, 0) == "Jointed (5 of 5 links locked)"
    assert jointed_label(2, 3, 0, 0) == "Jointed (2 of 5 links locked, 3 hooked)"
    assert jointed_label(0, 3, 2, 0) == "Jointed (3 of 5 links hooked, none locked, 2 fused)"
    assert jointed_label(0, 0, 5, 0) == "Jointed (0 of 5 links move: 5 fused)"
    assert jointed_label(0, 0, 0, 1) == "Jointed (0 of 1 link move: separate parts, as in the original)"
    assert jointed_label(1, 0, 0, 2) == "Jointed (1 of 1 link locked; 2 separate, as in the original)"
    for args in ((0, 3, 2, 0), (0, 0, 5, 0), (0, 0, 0, 1)):
        assert "locked" not in jointed_label(*args).replace("none locked", "")


def test_a_hook_needs_the_height_it_says():
    """The hook's layer budget: a lip needs more than a plain hook; both grow with the gap."""
    from ajslice.optimize.joints import hook_layers
    a = hook_layers(0.0875, 0.055, 0.002 / math.tan(math.radians(42.0)), 0.002, lip=True)
    b = hook_layers(0.0875, 0.055, 0.002 / math.tan(math.radians(42.0)), 0.002, lip=False)
    c = hook_layers(0.161, 0.0563, 0.002 / math.tan(math.radians(57.0)), 0.002, lip=False)
    assert a["end"] > b["end"] and c["end"] > b["end"] and a["end"] <= 250 < c["end"]
