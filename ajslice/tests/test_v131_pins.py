"""
v1.3.1 — the Jointed design as PIN-AND-HOLE joints on every link (`optimize.pins`, G5 ``joints="pins"``).

Mike 2026-11-08 09:06: "It should be a simple pin hole, the main body (or central part in this case) should remain
solid, with two, flat flanges on its side, vertical pillars to act as the pin, and the receiving body having the
accompanying hole, or vice versa … we no longer need to keep the circular loop geometry of the original joint";
09:11: "YES that image is the pin in mind"; 09:14: pins on every link, "dont overtrain on the manta sample. This should
be an articulated design gets a similar alteration when able"; the part set on the pin rests on top of the flange.

SYNTHETIC geometry only, built here: two parts linked by a tab in a tunnel, a star (one part, four linked to it), a
chain of four (the roles alternate), and the roles of an odd loop.
"""
from __future__ import annotations

import math

import pytest
import shapely
import shapely.affinity as aff

from ajslice.model import ProcessProfile, printed_arc_radius_for

H = 0.002
N = 80


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)                            # critical 40°


def _stack(bodies, name="SYNTH_pins"):
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import EMPTY, as_section
    n = len(bodies[0])
    secs = []
    for k in range(n):
        gs = [b[k] for b in bodies if b[k] is not None and not b[k].is_empty]
        secs.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
    xs = shapely.union_all([s for s in secs if not s.is_empty]).bounds
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * H for k in range(n)], layer_height_mm=H, name=name,
                        meta={"extents_mm": [xs[2] - xs[0], xs[3] - xs[1], n * H]})


def _tab(x_root: float, x_in: float):
    """A T-headed tab from x_root to x_in (+x), its head 0.4 wide: inside a chamber it cannot slide back out."""
    stem = shapely.box(x_root, -0.08, x_in - 0.15, 0.08)
    head = shapely.box(x_in - 0.15, -0.2, x_in, 0.2)
    return shapely.union_all([stem, head])


def _tab_and_tunnel(x0: float, w: float = 1.0, d: float = 0.8, gap: float = 0.1):
    """SYNTHETIC: part A = a block [x0 − w, x0] with a T-headed tab reaching +x into part B; part B = a block
    [x0 + gap, x0 + gap + w] whose chamber (layers 14–45, the tab on 20–39) holds the tab's head — the original's link
    holds: the tab can leave neither sideways nor up or down."""
    a = shapely.box(x0 - w, -d / 2, x0, d / 2)
    tab = _tab(x0 - 0.05, x0 + gap + 0.35)
    b = shapely.box(x0 + gap, -d / 2, x0 + gap + w, d / 2)
    tunnel = tab.buffer(0.04, join_style="mitre")
    A = [shapely.union_all([a, tab]) if 20 <= k < 40 else a for k in range(N)]
    B = [b.difference(tunnel) if 14 <= k < 46 else b for k in range(N)]
    return A, B


def _chain(n_parts: int):
    """SYNTHETIC: n_parts blocks in a row, each holding the previous one's T-headed tab in its chamber."""
    from ajslice.optimize.stack import as_section
    step = 1.1
    tabs = [_tab(i * step + 0.95, i * step + 1.45) for i in range(n_parts - 1)]
    bodies = []
    for i in range(n_parts):
        x0 = i * step
        blk = shapely.box(x0, -0.4, x0 + 1.0, 0.4)
        secs = []
        for k in range(N):
            g = blk
            if i + 1 < n_parts and 20 <= k < 40:                     # this part's tab, into the next part
                g = shapely.union_all([g, tabs[i]])
            if i > 0 and 14 <= k < 46:                                 # this part's chamber, around the previous tab
                g = g.difference(tabs[i - 1].buffer(0.04, join_style="mitre"))
            secs.append(as_section(g))
        bodies.append(secs)
    return bodies


def _star():
    """SYNTHETIC: a central block and four parts around it, each holding one of the centre's tabs in its tunnel."""
    from ajslice.optimize.stack import as_section
    centre = shapely.box(-0.6, -0.6, 0.6, 0.6)
    A, B = _tab_and_tunnel(0.6, w=0.9, d=0.7, gap=0.1)
    bodies = [[]]
    tabs, arms = [], []
    for ang in (0, 90, 180, 270):
        tabs.append([aff.rotate(A[k].difference(shapely.box(-10, -10, 0.55, 10)), ang, origin=(0, 0)) for k in range(N)])
        arms.append([as_section(aff.rotate(B[k], ang, origin=(0, 0))) for k in range(N)])
    bodies[0] = [as_section(shapely.union_all([centre] + [t[k] for t in tabs])) for k in range(N)]
    return bodies + arms


def _run(prof, bodies, name="SYNTH_pins"):
    from ajslice.optimize.joints import articulate_chevron
    st = _stack(bodies, name)
    return st, *articulate_chevron(st, prof, joints="pins")


@pytest.fixture(scope="module")
def pair_run(p300):
    from ajslice.optimize.stack import as_section
    A, B = _tab_and_tunnel(0.0)
    return _run(p300, [[as_section(x) for x in A], [as_section(x) for x in B]], "SYNTH_tab_tunnel")


@pytest.fixture(scope="module")
def chain_run(p300):
    return _run(p300, _chain(4), "SYNTH_chain4")


@pytest.fixture(scope="module")
def star_run(p300):
    return _run(p300, _star(), "SYNTH_star")


def _pins(rep):
    return [e for e in rep.params["links"] if e.get("state") == "assemble" and e.get("shape") == "pin_hole"]


def test_roles_alternate_from_the_largest_and_an_odd_loop_has_one_loose_link():
    from ajslice.optimize.pins import pin_roles
    links = [{"arch": 0, "tongue": 1}, {"arch": 1, "tongue": 2}, {"arch": 2, "tongue": 3}]
    level, clash = pin_roles(4, links, [1.0, 1.0, 5.0, 1.0])
    assert level[2] == 0 and level[1] == 1 and level[3] == 1 and level[0] == 0 and clash == []
    tri = [{"arch": 0, "tongue": 1}, {"arch": 1, "tongue": 2}, {"arch": 2, "tongue": 0}]
    level, clash = pin_roles(3, tri, [3.0, 2.0, 1.0])
    assert level[0] == 0 and len(clash) == 1                           # an odd loop: one link cannot alternate


def test_sizes_are_the_widest_single_drop_column_and_its_hole(p300):
    from ajslice.optimize.joints import joint_fit_mm
    from ajslice.optimize.pins import pin_hole_sizes
    fit = joint_fit_mm(p300)[0]
    sz = pin_hole_sizes(p300, 200, fit)
    d, L = p300.droplet_mm, p300.line_width_mm
    assert sz["arc"] == pytest.approx(min(1.5 * d, p300.pillar_max_diam_mm / 2))      # one column, ArcR capped
    assert 2 * sz["arc"] <= p300.pillar_max_diam_mm + 1e-12                           # classified as a pillar
    # v1.6 work-package M1 (2026-11-10): a drop prints stroke/2 + ArcR − droplet/2 (was ArcR + droplet/2) — 57.5 µm here, not 60
    assert sz["r_print"] == pytest.approx(printed_arc_radius_for(p300, sz["arc"]))
    assert sz["r_hole"] == pytest.approx(sz["r_print"] + fit)
    assert sz["R"] == pytest.approx(sz["r_hole"] + L) and sz["room"] == pytest.approx(2 * sz["R"])
    # v1.5 (P2/P3, 2026-11-09): maintainer 11:51 — the pad "up to 10 layers thick", and the pin "solid once printed": the
    # widest single Arc (45 µm) would leave a 60 µm core, so this pin is a traced circular print of its own disc
    assert sz["k_f"] == min(math.ceil(L / p300.layer_height_mm - 1e-9), 10)           # one line thick, ≤ 10 layers …
    assert sz["traced"] and sz["sec"] == pytest.approx(sz["r_print"])
    assert pin_hole_sizes(p300, 40, fit)["k_f"] == 10                                  # … ≤ a quarter of the height


def test_a_tab_in_a_tunnel_becomes_a_pin_and_hole(pair_run, p300):
    from ajslice.optimize.pins import pin_hole_sizes
    st, new, rep = pair_run
    pins = _pins(rep)
    assert len(pins) == 1 and rep.params["jointed_label"] == "Jointed · 1 pin"
    e = pins[0]
    assert e["hold"] in ("hooked", "locked") and e["moved_part"] and e["onto_part"]
    assert "pin and hole" in e["text"] and "lower it onto part" in e["text"]
    sz = pin_hole_sizes(p300, st.n_layers, rep.params["fit_um"] / 1000.0)
    k_f = sz["k_f"]
    assert e["pin_um"] == pytest.approx(2 * sz["r_print"] * 1000)    # the widest pin: its hole fits inside the part
    cx, cy = e["xy_mm"]
    pin = shapely.Point(cx, cy)
    # the flange is on the substrate under the pin, the pin a lone column above it (nothing within the hole's room)
    assert new.sections[0].contains(pin.buffer(sz["R"] * 0.98))
    above = new.sections[k_f + 2]
    part = next(p for p in getattr(above, "geoms", [above]) if p.contains(pin))
    assert part.area < math.pi * (e["pin_um"] / 2000.0) ** 2 * 1.05       # just the pin there
    assert above.difference(part).distance(pin) >= sz["R"] - 1e-6        # room for the part set on it


def test_the_part_with_the_hole_prints_apart_and_rests_on_the_flange(pair_run, p300):
    st, new, rep = pair_run
    e = _pins(rep)[0]
    off = e["offset_mm"]
    assert math.hypot(*off) > 0                                          # printed away from its place
    asm = rep.params["assembly"]
    mv = [b for b in asm["bodies"] if b["dz_layers"]]
    # v1.5 (P2, 2026-11-09): maintainer 11:51 "The pad in total to be up to 10 layers thick" — the flange too
    assert len(mv) == 1 and mv[0]["dz_layers"] == min(math.ceil(p300.line_width_mm / p300.layer_height_mm - 1e-9),
                                                      N // 4, 10)   # one line, ≤ a quarter of the height, ≤ 10 layers
    cx, cy = e["xy_mm"]
    hole_c = shapely.Point(cx + off[0], cy + off[1])
    r_hole = e["hole_um"] / 2000.0
    for k in (0, 10, 30):                                                # a hole through the part, its wall around it
        s = new.sections[k]
        assert s.distance(hole_c) >= r_hole - 1e-6
        assert s.buffer(1e-6).intersects(hole_c.buffer(r_hole + 0.5 * p300.line_width_mm))


def test_the_pinned_design_slices_with_no_fail_and_its_parts_stay_apart(pair_run, chain_run, star_run, p300):
    from ajslice.optimize.joints import _min_gap
    from ajslice.optimize.repair import fail_layers
    from ajslice.optimize.skeleton import section_bodies
    from ajslice.pipeline import slice_sections
    for st, new, rep in (pair_run, chain_run, star_run):
        assert fail_layers(slice_sections(new, p300, name="t")) == [], rep.summary
        assert not [w for w in rep.warnings if "within" in w or "one piece" in w], rep.warnings
        assert len(section_bodies(new.sections)) == len(section_bodies(st.sections))   # never fused
        assert rep.params["fused_links"] == 0


def test_a_chain_alternates_pin_parts_and_hole_parts(chain_run):
    st, new, rep = chain_run
    pins = _pins(rep)
    assert len(pins) == 3 and rep.params["jointed_label"] == "Jointed · 3 pins"
    roles = rep.params["roles"]
    seq = [roles[str(i)] for i in range(1, 5)]
    assert all(seq[i] != seq[i + 1] for i in range(3))                  # no part two flanges up
    assert all(e["moved_part"] in [str(i) for i in range(1, 5) if roles[str(i)] == "hole"] for e in pins)


def test_a_star_puts_the_flanges_and_pins_on_the_centre(star_run):
    st, new, rep = star_run
    pins = _pins(rep)
    assert len(pins) == 4 and rep.params["jointed_label"] == "Jointed · 4 pins"
    centre = {e["onto_part"] for e in pins}
    assert len(centre) == 1                                             # every pin on one part: the centre …
    c = centre.pop()
    assert rep.params["roles"][c] == "pin" and sum(1 for v in rep.params["roles"].values() if v == "hole") == 4


def test_the_hold_gate_checks_the_parts_set_on_their_pins(pair_run, chain_run, p300):
    from ajslice.optimize.hold import hold_gate
    for st, new, rep in (pair_run, chain_run):
        why, info = hold_gate(new, [rep], p300)
        assert why is None, why
        assert info["pose"] == "assembled"
        assert all(v in ("hooked", "locked") for v in info["links"].values()), info


def test_no_room_for_a_pin_is_said_with_the_room_it_needs(p300):
    from ajslice.optimize.joints import joint_fit_mm
    from ajslice.optimize.pins import _place, pin_hole_sizes
    from ajslice.optimize.stack import as_section
    sz = pin_hole_sizes(p300, N, joint_fit_mm(p300)[0])
    P = [as_section(shapely.box(-1, -1, 0, 1))] * N
    C = [as_section(shapely.box(0.06, -0.05, 0.16, 0.05))] * N        # a small part right by P …
    other = as_section(shapely.box(0.2, -1, 1.2, 1))                   # … with another part right by it
    r = _place(P, C, P[0], other, other, [], (0.1, 0.0), sz, 0.0875)
    assert not r["ok"] and "no room for a pin" in r["why"] and f"{sz['room'] * 1000:,.0f} µm" in r["why"]


def test_the_lines_and_the_title_say_pin(pair_run):
    from ajslice.optimize.joints import jointed_title, link_kind, link_line
    st, new, rep = pair_run
    e = _pins(rep)[0]
    assert link_kind(e) == "pin"
    ln = link_line(e)
    assert ln["line"].startswith("Link 1: pin — set part") and len(ln["line"]) <= 90
    assert jointed_title([e, dict(e, link=2)]) == "Jointed · 2 pins"
    loose = {"link": 3, "state": "loose", "need_um": 280.0, "pins": True}
    assert link_line(loose)["line"] == "Link 3: loose: no pin fits — needs ≈ 280 µm of room"
    assert jointed_title([e, loose]) == "Jointed · 1 pin, 1 loose"


def test_scored_as_assembled_the_parts_stay_as_many_as_the_model_has(pair_run, star_run):
    """Mike 2026-11-08 09:46: "the number of bodies you detect should be the number of final bodies made, unless fused
    together" — the assembled pose the scores read lifts each part set on a pin clear of its flange, so the scores
    count the model's parts (1.3's XY-only pose merged them with the flanges: "joins 6 bodies into 1")."""
    from ajslice.optimize.candidates import assembled_stack
    from ajslice.optimize.metrics import bodies
    for st, new, rep in (pair_run, star_run):
        asm = assembled_stack(new, [rep])
        assert asm is not None and asm.meta["pose"] == "assembled"
        lift = max(b["dz_layers"] for b in rep.params["assembly"]["bodies"])
        assert asm.n_layers == new.n_layers + lift + 1
        assert bodies(asm) == bodies(st) == bodies(new)
