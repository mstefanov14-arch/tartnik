"""
Tartnik 1.7 WP-J1 — articulation housekeeping: how articulated models are named, counted, scored and laid out
(`docs/v1.7/TARTNIK_v1.7_INSTRUCTIONS.md` §6 WP-J1, items 1–8; evidence `docs/v1.7/notes/joints.md` §5).

1. a pin design is never called "Chevron joints", the bridged Solid body never "Low-poly body";
2. the Jointed title counts parts where it says parts;
3. one count of bodies: the summary's "bodies a → b" are the joint code's parts;
4. a design of loose parts only is scored and counted as it prints; a design scored as assembled says why it has no
   "how close" match;
5. the pin chain lays loose parts apart as the Loose parts design does (`joints.separate_in_place`);
6. a loose link's reason is the real one;
7. two links never set a pin in one hole;
8. linked bodies the original holds none of are "separate parts, not articulated" (Mike 2026-11-12 19:30, D-121).

SYNTHETIC geometry only: built here, or the committed fixtures under fixtures/optimizer/synthetic.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import shapely

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import OpReport

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"
H = 0.002
N = 80


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


# ------------------------------------------------------------------------------------------------------------------ #
# 2. the title
# ------------------------------------------------------------------------------------------------------------------ #
def test_the_jointed_title_counts_parts_where_it_says_parts():
    from ajslice.optimize.joints import jointed_title
    chain = [{"state": "loose", "body_index": [0, 1]}, {"state": "loose", "body_index": [1, 2]}]
    assert jointed_title(chain) == "Jointed · 3 loose parts"                 # 2 links, 3 parts
    assert jointed_title(chain, n_parts=6) == "Jointed · 6 loose parts"      # the design's parts, when given
    one = [{"state": "separate", "body_index": [0, 4]}]
    assert jointed_title(one, n_parts=7) == "Jointed · 7 separate parts"     # FlyinProp's 1.6.0 "1 separate part"
    assert jointed_title(one) == "Jointed · 2 separate parts"
    mixed = [{"state": "loose", "body_index": [0, 1]}, {"state": "separate", "body_index": [1, 2]}]
    assert jointed_title(mixed) == "Jointed · 3 loose parts"                 # no link moves: every part prints loose
    # a record that names no part is counted by its links, and never called parts
    assert jointed_title([{"state": "loose"}] * 5) == "Jointed · 5 loose"
    # titles that count links that move are unchanged
    pin = {"state": "assemble", "shape": "pin_hole", "body_index": [0, 1]}
    assert jointed_title([pin] * 5, n_parts=6) == "Jointed · 5 pins"
    assert jointed_title([pin, {"state": "loose", "body_index": [1, 2]}], n_parts=3) == "Jointed · 1 pin, 1 loose"


# ------------------------------------------------------------------------------------------------------------------ #
# 1. names in notes and progress lines
# ------------------------------------------------------------------------------------------------------------------ #
def test_a_pin_design_and_the_bridged_body_are_named_for_what_they_are(p300):
    from ajslice.optimize.candidates import candidate_name
    pins = OpReport(op="articulate_chevron", params={"joints": "pins in loops"})     # as `pins._loop_pins` leaves it
    assert candidate_name([pins], p300) == "Pin joints"
    assert candidate_name([OpReport(op="articulate_chevron", params={"joints": "pins"})], p300) == "Pin joints"
    inplace = OpReport(op="articulate_chevron", params={"joints": "pins in loops", "loose_in_place": True})
    assert candidate_name([inplace], p300) == "Pin joints, loose parts cut in place"     # (its own note, B-14)
    loose = OpReport(op="articulate_chevron", params={"loose_only": True})
    assert candidate_name([loose], p300) == "Loose parts"
    bridged = OpReport(op="lowpoly_rigid", params={"mode": "bridge"})
    assert candidate_name([bridged], p300) == "Solid body (bridged)"
    assert candidate_name([OpReport(op="lowpoly_rigid", params={})], p300) == "Low-poly body"   # the remake keeps it
    for r in (pins, loose, bridged):
        assert "chevron" not in candidate_name([r], p300).lower()


# ------------------------------------------------------------------------------------------------------------------ #
# 6. a loose link's reason
# ------------------------------------------------------------------------------------------------------------------ #
def test_a_loose_link_of_the_pin_design_gives_its_real_reason():
    from ajslice.optimize.pins import _entry
    g, h = 0.0875, 0.002
    knob = {"i": 0, "a": 0, "b": 1, "kind_": "loose", "orig": "locked",
            "why": "part 1 would lose 47 % of itself inside part 2's outline"}
    e = _entry(knob, {"room": 0.09}, g, h, {}, {}, {}, [], loop=True)
    assert "47 %" in e["text"] and "a pin needs" not in e["text"] and e["need_um"] is None
    small = dict(knob, why="the loop's hole is 55 µm across at its narrowest; a pin of one drop needs 90 µm",
                 small={"hole_mm": 0.055, "need_mm": 0.09})
    e2 = _entry(small, {"room": 0.09}, g, h, {}, {}, {}, [], loop=True)
    assert e2["need_um"] == 90.0 and e2["text"].count("90 µm") == 1           # said once, by the size reason
    # laid apart: where it prints, and why not in place
    apart = dict(knob, apart=1, apart_why="separating them in place would cut 43 % of one part away, so they print "
                                          "apart")
    e3 = _entry(apart, {"room": 0.09}, g, h, {1: (0.0, 1.5)}, {}, {}, [], loop=True)
    assert e3["apart"] and e3["moved_part"] == "2" and "prints 1.5 mm toward" in e3["text"]
    assert "43 %" in e3["text"]


def _pair_stack():
    """SYNTHETIC (test_v14_loop_pins' pair): part A, a block with a post on a bar through part B's floating ring."""
    from ajslice.tests.test_v14_loop_pins import _pair, _stack
    return _stack(_pair(), "SYNTH_j1_pair")


def test_the_loose_parts_design_cites_no_joint_it_does_not_build(p300):
    from ajslice.optimize.joints import articulate_chevron, link_lines
    new, rep = articulate_chevron(_pair_stack(), p300, loose_only=True)
    texts = [e["text"] for e in rep.params["links"]] + [x["line"] for x in link_lines(rep)] + [rep.summary]
    for t in texts:
        low = t.lower()
        assert "pin hinge" not in low and "hook" not in low and "chevron" not in low, t
    assert all(e.get("need_um") is None and not e.get("joint_at") for e in rep.params["links"])
    assert rep.params["jointed_label"] == "Jointed · 2 loose parts"


# ------------------------------------------------------------------------------------------------------------------ #
# 7. two links, one hole
# ------------------------------------------------------------------------------------------------------------------ #
RING_C, RING_IN, RING_OUT = (0.0, 0.0), 0.26, 0.42


def _two_knobs_one_ring():
    """SYNTHETIC: part B, a block (+y) with a floating ring (hole Ø 520 µm, layers 30–49; its legs where |y| > the
    hole's radius, layers 0–29); parts A (from −x) and C (from +x), each a block with a bar on the substrate (layers
    0–19) out to a post Ø 120 µm that stands up through the SAME hole (layers 0–69), 240 µm apart."""
    from ajslice.optimize.stack import as_section
    c = RING_C
    a = shapely.Point(c).buffer(RING_OUT, quad_segs=16).difference(shapely.Point(c).buffer(RING_IN, quad_segs=16))
    legs = a.difference(shapely.box(-1, -RING_IN, 1, RING_IN))
    blk_b = shapely.box(-0.5, RING_OUT - 0.02, 0.5, RING_OUT + 0.8)
    ring = [as_section(shapely.union_all([blk_b, a if 30 <= k < 50 else legs if k < 30 else shapely.Polygon()]))
            for k in range(N)]

    def knob(sign):
        px = sign * 0.12
        x_edge = sign * 1.2
        blk = shapely.box(min(x_edge, x_edge + sign * 1.0), -0.4, max(x_edge, x_edge + sign * 1.0), 0.0)
        bar = shapely.box(min(px, x_edge), -0.05, max(px, x_edge), 0.05)
        post = shapely.Point(px, 0.0).buffer(0.06, quad_segs=16)
        return [as_section(shapely.union_all([blk, bar, post] if k < 20 else [blk, post] if k < 70 else [blk]))
                for k in range(N)]
    return [knob(-1), ring, knob(+1)]


def test_loop_hole_passes_over_a_hole_another_pin_took():
    from ajslice.optimize.pins import loop_hole
    bodies = _two_knobs_one_ring()
    first = loop_hole(bodies, 0, 1)
    assert first is not None and first["C"] == 1                            # the ring's hole
    assert loop_hole(bodies, 2, 1, taken=[(first["C"], first["H"])]) is None    # no other hole of these parts
    assert loop_hole(bodies, 2, 1, taken=[(0, first["H"])])["C"] == 1           # (a hole of another part: free)


def test_two_links_never_set_a_pin_in_one_hole(p300):
    from ajslice.optimize.pins import articulate_pins
    from ajslice.tests.test_v14_loop_pins import _stack
    st = _stack(_two_knobs_one_ring(), "SYNTH_j1_two_knobs")
    new, rep = articulate_pins(st, p300)
    links = rep.params["links"]
    pins = [e for e in links if e.get("state") == "assemble"]
    assert len(links) == 2 and len(pins) <= 1, [e["text"] for e in links]
    centres = [tuple(round(v, 4) for v in e["xy_mm"]) for e in pins]
    assert len(set(centres)) == len(centres)
    for e in links:                                                          # every other link: loose, said why
        if e not in pins:
            assert e["state"] == "loose" and e["text"].split(" — ", 1)[1].split(";")[0], e["text"]
    # (here a pin's pad would cover the other post in the hole, so neither pin stands: the hole the first link was
    # refused is handed to the second in the next round, which is refused for its own reason)
    assert rep.params["rounds"] >= 2 or pins


# ------------------------------------------------------------------------------------------------------------------ #
# 3. / 4. counts and scores
# ------------------------------------------------------------------------------------------------------------------ #
def _g5(links, before=6, after=6):
    return OpReport(op="articulate_chevron", params={"links": links}, elements_before={"bodies": before},
                    elements_after={"bodies": after})


def test_only_a_design_with_a_joint_to_assemble_is_scored_as_assembled():
    from ajslice.optimize.candidates import assembles
    assert not assembles([_g5([{"state": "loose"}, {"state": "separate"}])])
    assert assembles([_g5([{"state": "assemble", "shape": "pin_hole"}, {"state": "loose"}])])
    assert not assembles([OpReport(op="widen_below")])


def test_the_bodies_count_is_the_joint_codes_parts():
    import types
    from ajslice.optimize.candidates import joint_bodies
    m = types.SimpleNamespace(elements={"bodies": (6, 1), "holes": (0, 0)})             # as `compare` counted them
    joint_bodies(m, [_g5([{"state": "loose"}], before=7, after=7)], None)
    assert m.elements["bodies"] == (7, 7)                                            # parts found = parts made
    m2 = types.SimpleNamespace(elements={"bodies": (6, 5)})
    g4 = OpReport(op="lowpoly_rigid", params={"mode": "bridge"}, elements_before={"bodies": 7},
                  elements_after={"bodies": 6})
    joint_bodies(m2, [OpReport(op="widen_bores"), g4], None)
    assert m2.elements["bodies"] == (7, 6)
    m3 = types.SimpleNamespace(elements={"bodies": (2, 2)})
    joint_bodies(m3, [OpReport(op="widen_below")], None)                               # not an articulated output
    assert m3.elements["bodies"] == (2, 2)


# ------------------------------------------------------------------------------------------------------------------ #
# 8. separate parts, not articulated
# ------------------------------------------------------------------------------------------------------------------ #
def _stack_of(name, prof, **kw):
    import trimesh
    from ajslice.optimize.stack import stack_from_mesh
    return stack_from_mesh(trimesh.load(str(SYN / f"{name}.stl")), prof, name=name, **kw)


def test_the_originals_hold_decides_whether_parts_are_linked(p300):
    from ajslice.optimize.candidates import (BodyInfo, SEPARATE_CHAIN, SEPARATE_FALLBACK_CHAIN, _chains, available_ops,
                                             original_held)
    from ajslice.optimize.contracts import Diagnosis
    assert original_held(_stack_of("SYNTH_parts_apart", p300), p300) == 0          # two blocks 50 µm apart
    assert original_held(_stack_of("SYNTH_pin_hinge", p300), p300) == 2            # a pin through a loop: held
    info = BodyInfo(2, 2, False, 1)
    assert info.articulated and not info.separate                                    # (not checked yet: as before)
    info.held = 0
    assert info.separate
    ops, _ = available_ops()
    diag = Diagnosis(reasons=[], printable=False, suggested_ops=())
    for intent in ("preserve", "solid"):
        ch = _chains(intent, diag, ops, 40.0, False, info)
        # G5 as 1.6 made these parts' design (every link separate), then every part laid apart — no Solid body.
        # 2026-11-15 (work-package, maintainer 14:55 on a part that can leave one way: "separate parts"): G5 reads a link the
        # original only hooks as separate parts too (``join_hooked`` False); the chains are otherwise the same.
        # 2026-11-16 (work-package): process rule, answer 2 (lay a loose pair apart: "correct.") and 2026-11-16
        # 10:14 ("for loose parts and designs, (such as the manta) yes, you can just split and spread a bit more"):
        # one chain — every part whole, where it is or laid apart; the 1.6 cut only behind SEPARATE_CUT_LAST (off)
        assert ch == [(SEPARATE_CHAIN, [("articulate_chevron", {"loose_only": True, "join_hooked": False,
                                                                "separate_apart": True})])]
        import ajslice.optimize.candidates as C_
        C_.SEPARATE_CUT_LAST = True
        try:
            assert _chains(intent, diag, ops, 40.0, False, info)[1:] == [
                (C_.SEPARATE_CUT_CHAIN, [("articulate_chevron", {"joints": "pins", "join_hooked": False})]),
                (SEPARATE_FALLBACK_CHAIN, [("articulate_chevron", {"loose_only": True, "join_hooked": False,
                                                                   "separate_apart": False})])]
        finally:
            C_.SEPARATE_CUT_LAST = False
    info.held = 1
    assert not info.separate and len(_chains("preserve", diag, ops, 40.0, False, info)) == 5


@pytest.fixture(scope="module")
def apart_run(p300):
    import trimesh
    from ajslice.optimize.candidates import optimize
    return optimize(trimesh.load(str(SYN / "SYNTH_parts_apart.stl")), p300, intent="preserve", target_height_mm=None)


def test_parts_the_original_holds_none_of_give_one_design_of_separate_parts(apart_run):
    """D-121 (Mike 2026-11-12 19:30, "Separate, not articulated"): SYNTH_parts_apart (two blocks 50 µm apart, the
    original holds neither) gives one design, nothing fused, no Jointed / Solid body pair (1.6.0: two panes)."""
    from ajslice.optimize.candidates import SEPARATE_CHAIN
    res = apart_run
    assert [c.name for c in res] == [SEPARATE_CHAIN], [c.name for c in res]
    assert not res.articulated and res.separate and not res.not_offered
    c = res[0]
    assert c.metrics.fail_layers == 0 and tuple(c.metrics.elements["bodies"]) == (2, 2)
    assert not any(r.op == "lowpoly_rigid" for r in c.ops)
    # as 1.6.0's Jointed design of these parts (the baseline: ×0.959 material, 0.959 volume match), nothing worse
    assert c.metrics.volume_iou >= 0.95, c.metrics.volume_iou


def test_the_app_shows_a_design_of_separate_parts_as_one_design(apart_run):
    """The Optimize sheet's pair logic (`gui.design`, `gui.optimizer.pair_order`) reads the engine's flag (G5's
    ``params["separate_parts"]``), not the name: no Jointed half, no Solid body half, no "not offered" pane."""
    pytest.importorskip("PySide6")
    from ajslice.gui import design as D
    from ajslice.gui.optimizer import pair_kind, pair_order
    cands = list(apart_run)
    c = cands[0]
    assert D.is_separate(c) and not D.is_jointed(c) and not D.is_solid_body(c) and pair_kind(c) is None
    assert D.articulated_pair(cands) == (None, None)
    order, pair, missing = pair_order(cands, held=[], run=apart_run)
    assert order == cands and pair == (None, None) and missing == []
    assert D.design_label(c) is None                                  # the pane's title is the design's own name
    # a held pair's Jointed design is still the Jointed half
    j = types_cand([OpReport(op="articulate_chevron", params={"jointed_label": "Jointed · 1 pin"})])
    assert D.is_jointed(j) and not D.is_separate(j)


def types_cand(ops):
    import types
    return types.SimpleNamespace(name="x", ops=ops, metrics=None, stack=None)


def test_a_pair_the_original_holds_hooked_is_separate_parts(p300):
    """A part the original holds only one way (hooked: test_v14's knob post through a floating ring, the knob part
    free to drop out downward).  Wave 1 counted it held (articulated, "Jointed · 1 pin" + Solid body, plan change
    14).  2026-11-15 (WP-J2c): Mike, asked whether a part that can leave in only one direction is held, answered
    "separate parts" (14:55) — the model is separate parts: one design, no pin, no Solid body."""
    from ajslice.optimize.candidates import SEPARATE_CHAIN, optimize, original_held
    from ajslice.optimize.hold import hold_check
    st = _pair_stack()
    from ajslice.tests.test_v14_loop_pins import _pair
    r = hold_check(_pair(), H)
    assert r.n_held == 0 and r.pair(0, 1)["level"] == "hooked"         # no part fully held, the pair hooked
    assert original_held(st, p300) == 0
    res = optimize(st, p300, intent="preserve", operators=("articulate_chevron", "lowpoly_rigid"))
    names = [c.name for c in res]
    assert res.separate and not res.articulated, names
    assert names == [SEPARATE_CHAIN], (names, res.notes)
    links = next(r_ for r_ in res[0].ops if r_.op == "articulate_chevron").params["links"]
    assert all(e["state"] == "separate" and e["original_hold"] == "hooked" for e in links), links
    assert res[0].metrics.fail_layers == 0


def _keyring_stack(w_h: float = 40.0):
    """SYNTHETIC keyring pair (ours): V an upright rectangular loop (x-z; posts 60 µm, 40 µm thick, 240 × 300 µm), H
    a flat loop (x-y; wire `w_h`, 60 µm tall, at 120–180 µm) round V's right post 20 µm clear, each on an arm to a
    300 × 300 µm block.  The original holds them (locked); H's hole, 80 µm, takes no pin."""
    from ajslice.optimize.contracts import SectionStack
    from ajslice.optimize.stack import as_section

    def B(x0, x1, y0, y1, z0, z1):
        return (shapely.box(x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000), z0, z1)
    V = [B(0, 60, -20, 20, 0, 300), B(180, 240, -20, 20, 0, 300), B(0, 240, -20, 20, 240, 300),
         B(0, 240, -20, 20, 0, 60), B(-300, -100, -150, 150, 0, 300), B(-100, 0, -20, 20, 0, 60)]
    hx0, hx1, hy = 160.0, 260.0, 40.0
    Hs = [B(hx0 - w_h, hx0, -hy - w_h, hy + w_h, 120, 180), B(hx1, hx1 + w_h, -hy - w_h, hy + w_h, 120, 180),
          B(hx0 - w_h, hx1 + w_h, -hy - w_h, -hy, 120, 180), B(hx0 - w_h, hx1 + w_h, hy, hy + w_h, 120, 180),
          B(hx1 + w_h, hx1 + w_h + 150, -w_h / 2, w_h / 2, 120, 180),
          B(hx1 + w_h + 150, hx1 + w_h + 450, -150, 150, 0, 180)]
    n = 150
    secs = []
    for k in range(n):
        z = (k + 0.5) * 2.0
        secs.append(as_section(shapely.union_all([p for p, a, b in V + Hs if a <= z < b])))
    xs = shapely.union_all([s for s in secs if not s.is_empty]).bounds
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * H for k in range(n)], layer_height_mm=H, name="SYNTH_j1_kr",
                        meta={"extents_mm": [xs[2] - xs[0], xs[3] - xs[1], n * H]})


def test_when_the_laid_apart_pin_design_does_not_print_the_in_place_one_is_offered(p300, monkeypatch):
    """B-14 (nothing 1.6.0 offered is lost; the orchestrator's scorecard, SYNTH_v170_kr_wire40): the pin chain lays a
    loose part apart (item 5); when neither that design nor the Loose parts design is offered, the same chain with
    its loose links cut apart in place, as 1.6.0 made it, is tried last.  The laid-apart design is refused here by the
    offer gate (forced, test): on the keyring pair it prints (ours), and the fixture whose laid-apart design fails is
    not on this branch."""
    from ajslice.optimize import candidates as C
    real = C.stl_gate

    def gate(st, reps, res, profile, **kw):
        g5 = next((r for r in reps if r.op == "articulate_chevron"), None)
        pa = (g5.params or {}) if g5 is not None else {}
        if (str(pa.get("joints") or "").startswith("pins") and not pa.get("loose_in_place") and any(
                e.get("apart") for e in pa.get("links") or [])) or pa.get("loose_only"):
            return st, reps, res, "forced failure of the laid-apart design (test)"   # (pin chain and Loose parts)
        return real(st, reps, res, profile, **kw)
    monkeypatch.setattr(C, "stl_gate", gate)
    res = C.optimize(_keyring_stack(), p300, intent="preserve", operators=("articulate_chevron",))
    assert res.articulated and not res.separate
    # changed 2026-11-21 (1.7a A3, FOLLOWUPS_v1.7a row P; process rule): the Jointed output by its kind — a
    # design that sets no joint is named "Loose parts · N, no joint" (was found by its name "Jointed · …")
    j = [c for c in res if C._kind_of(c) == "jointed"]
    assert j, ([c.name for c in res], res.notes)
    g5 = next(r for r in j[0].ops if r.op == "articulate_chevron")
    assert g5.params.get("loose_in_place") and all(not e.get("apart") for e in g5.params["links"])
    assert any(e.get("gives_way") is not None or "gives way" in e["text"] for e in g5.params["links"])
    warns = [w for r in j[0].ops for w in (r.warnings or [])]
    assert any("cut apart in place" in w for w in warns), warns
    assert any(s.get("chain") == C.JOINTED_PINS_CHAIN for s in res.skipped)
    assert any(s.get("chain") == C.JOINTED_FALLBACK_CHAIN for s in res.skipped)     # (Loose parts tried first)


def test_the_keyring_pair_lays_its_loose_part_apart_and_skips_the_in_place_try(p300):
    """The other side of the same rule: where the laid-apart design prints, the in-place chain is not run."""
    from ajslice.optimize import candidates as C
    res = C.optimize(_keyring_stack(), p300, intent="preserve", operators=("articulate_chevron",))
    j = next(c for c in res if C._kind_of(c) == "jointed")      # changed 2026-11-21 (1.7a A3, row P): by its kind
    g5 = next(r for r in j.ops if r.op == "articulate_chevron")
    assert not g5.params.get("loose_in_place") and any(e.get("apart") for e in g5.params["links"])
    assert not any(s.get("chain") == C.JOINTED_INPLACE_CHAIN for s in res.skipped)
